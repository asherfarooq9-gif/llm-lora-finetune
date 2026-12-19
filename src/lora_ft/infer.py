"""Greedy generation helpers shared by the inference CLI and the evaluation script."""

from __future__ import annotations

from typing import Any

import torch

from .errors import DataError
from .templating import render_prompt


@torch.no_grad()
def generate_text(
    model: Any,
    tokenizer: Any,
    instruction: str,
    system: str | None = None,
    max_new_tokens: int = 64,
    max_instruction_chars: int = 2000,
) -> str:
    """Greedy-decode a reply. Greedy keeps before/after comparisons reproducible."""
    if not instruction.strip():
        raise DataError("instruction is empty")
    if len(instruction) > max_instruction_chars:
        raise DataError(f"instruction longer than {max_instruction_chars} characters")
    prompt = render_prompt(tokenizer, instruction, system)
    enc = tokenizer(prompt, return_tensors="pt", add_special_tokens=False)
    enc = {k: v.to(model.device) for k, v in enc.items()}
    was_training = model.training
    model.eval()
    try:
        # Do NOT pass eos_token_id: the model's generation_config may list the chat model's real
        # end-of-turn token(s) (e.g. <end_of_turn>), which differ from tokenizer.eos_token.
        kwargs: dict[str, Any] = {}
        if getattr(model.generation_config, "eos_token_id", None) is None:
            kwargs["eos_token_id"] = tokenizer.eos_token_id
        out = model.generate(
            **enc,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
            **kwargs,
        )
    finally:
        model.train(was_training)
    new_tokens = out[0, enc["input_ids"].shape[1] :]
    return str(tokenizer.decode(new_tokens, skip_special_tokens=True)).strip()
