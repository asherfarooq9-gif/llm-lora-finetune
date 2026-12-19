"""Prompt templating through the tokenizer's own chat template.

Why not hand-written prompt strings: each model family has its own special tokens and
turn markers; training on the wrong format silently degrades the fine-tune. We delegate to
``tokenizer.apply_chat_template`` and FAIL CLOSED if the template is missing or if the
rendered prompt is not a strict prefix of the rendered full conversation (which would make
completion-only loss masking wrong).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .data import Example
from .errors import TemplateError


def messages_for(instruction: str, system: str | None = None) -> list[dict[str, str]]:
    msgs: list[dict[str, str]] = []
    if system:
        msgs.append({"role": "system", "content": system})
    msgs.append({"role": "user", "content": instruction})
    return msgs


def to_prompt_completion(ex: Example, system: str | None = None) -> dict[str, Any]:
    """TRL 'conversational prompt-completion' record; TRL applies the chat template itself
    and (by default) computes loss on the completion only."""
    return {
        "prompt": messages_for(ex.instruction, system),
        "completion": [{"role": "assistant", "content": ex.response}],
    }


def require_chat_template(tokenizer: Any) -> None:
    if not getattr(tokenizer, "chat_template", None):
        raise TemplateError(
            "tokenizer has no chat_template; use an instruct/chat model or set one explicitly"
        )


def render_prompt(tokenizer: Any, instruction: str, system: str | None = None) -> str:
    """Prompt text ending with the assistant-turn opener (what the model must continue)."""
    require_chat_template(tokenizer)
    text = tokenizer.apply_chat_template(
        messages_for(instruction, system), tokenize=False, add_generation_prompt=True
    )
    return str(text)


def render_full(tokenizer: Any, ex: Example, system: str | None = None) -> str:
    require_chat_template(tokenizer)
    msgs = [*messages_for(ex.instruction, system), {"role": "assistant", "content": ex.response}]
    return str(tokenizer.apply_chat_template(msgs, tokenize=False))


@dataclass(frozen=True)
class Encoded:
    input_ids: list[int]
    labels: list[int]  # -100 on prompt tokens


def encode_example(tokenizer: Any, ex: Example, system: str | None = None) -> Encoded:
    """Tokenise prompt+completion with labels masked on the prompt (completion-only loss)."""
    prompt = render_prompt(tokenizer, ex.instruction, system)
    full = render_full(tokenizer, ex, system)
    if not full.startswith(prompt):
        raise TemplateError("rendered prompt is not a prefix of the rendered conversation")
    p_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
    f_ids = tokenizer(full, add_special_tokens=False)["input_ids"]
    if f_ids[: len(p_ids)] != p_ids:
        raise TemplateError("tokenisation of prompt is not a prefix of tokenisation of full text")
    labels = [-100] * len(p_ids) + f_ids[len(p_ids) :]
    return Encoded(input_ids=f_ids, labels=labels)


def filter_by_tokens(
    tokenizer: Any, examples: list[Example], max_len: int, system: str | None = None
) -> tuple[list[Example], int]:
    """Drop examples longer than max_len tokens (truncating would cut the answer silently)."""
    kept = [e for e in examples if len(encode_example(tokenizer, e, system).input_ids) <= max_len]
    return kept, len(examples) - len(kept)
