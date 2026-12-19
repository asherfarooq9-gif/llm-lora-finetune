"""Merge a LoRA adapter into the base weights and export a standalone model directory."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from .errors import ConfigError


def check_output_dir(path: str | Path) -> Path:
    """Refuse to write into a non-empty directory (never overwrite someone's files)."""
    out = Path(path)
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        raise ConfigError(f"merge output must be a new or empty directory: {out}")
    return out


def merge_and_save(peft_model: Any, tokenizer: Any, out_dir: str | Path) -> Path:
    """Fold LoRA deltas into the base weights (W + BA*scale) and save safetensors + tokenizer."""
    out = check_output_dir(out_dir)
    merged = peft_model.merge_and_unload()
    out.mkdir(parents=True, exist_ok=True)
    merged.save_pretrained(str(out), safe_serialization=True)
    tokenizer.save_pretrained(str(out))
    return out
