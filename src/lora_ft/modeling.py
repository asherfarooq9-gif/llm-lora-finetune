"""Loading the base model/tokenizer from a PINNED revision, plus LoRA helpers.

The Hugging Face download path is NOT exercised in this repo's tests (the build sandbox
cannot reach huggingface.co); tests inject the tiny local stand-in from ``tiny.py``.
"""

from __future__ import annotations

from typing import Any

import torch
from peft import LoraConfig, PeftModel, prepare_model_for_kbit_training
from transformers import AutoModelForCausalLM, AutoTokenizer

from .config import Config, LoraSection, ModelConfig

_DTYPES = {"float32": torch.float32, "bfloat16": torch.bfloat16, "float16": torch.float16}


def load_tokenizer(cfg: ModelConfig) -> Any:
    tok = AutoTokenizer.from_pretrained(
        cfg.name_or_path, revision=cfg.revision, trust_remote_code=cfg.trust_remote_code
    )
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token  # many causal LMs ship without a pad token
    return tok


def load_base_model(cfg: ModelConfig) -> Any:
    """Load the base causal LM. ``load_in_4bit`` is the QLoRA path (CUDA + bitsandbytes only;
    NOT tested in this repo)."""
    kwargs: dict[str, Any] = {}
    if cfg.dtype != "auto":
        kwargs["dtype"] = _DTYPES[cfg.dtype]
    if cfg.load_in_4bit:
        from transformers import BitsAndBytesConfig

        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
        )
        kwargs["device_map"] = "auto"
    model = AutoModelForCausalLM.from_pretrained(
        cfg.name_or_path,
        revision=cfg.revision,
        trust_remote_code=cfg.trust_remote_code,
        **kwargs,
    )
    if cfg.load_in_4bit:
        model = prepare_model_for_kbit_training(model)
    return model


def build_lora_config(section: LoraSection) -> LoraConfig:
    return LoraConfig(
        r=section.r,
        lora_alpha=section.alpha,
        lora_dropout=section.dropout,
        target_modules=section.target_modules,
        bias="none",
        task_type="CAUSAL_LM",
    )


def trainable_parameters(model: Any) -> tuple[int, int]:
    """(trainable, total) parameter counts."""
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return trainable, sum(p.numel() for p in model.parameters())


def load_adapter(base_model: Any, adapter_dir: str) -> PeftModel:
    """Attach a saved adapter for inference/eval (frozen)."""
    return PeftModel.from_pretrained(base_model, adapter_dir, is_trainable=False)


def load_for_inference(cfg: Config, adapter_dir: str, quantized: bool = True) -> tuple[Any, Any]:
    """Load base + adapter. ``quantized=False`` ignores ``load_in_4bit`` (needed for merging:
    folding LoRA deltas into 4-bit weights is lossy, so the merge base is loaded unquantised)."""
    model_cfg = cfg.model if quantized else cfg.model.model_copy(update={"load_in_4bit": False})
    return load_adapter(load_base_model(model_cfg), adapter_dir), load_tokenizer(cfg.model)
