"""YAML + CLI-override configuration, validated at startup.

Why pydantic with ``extra="forbid"``: a typo such as ``train.learning_rat`` must fail
loudly at startup instead of silently training with a default.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from .errors import ConfigError

# Floating refs defeat reproducibility: the same config could fetch different weights tomorrow.
_FLOATING_REVISIONS = {"main", "master", "head", "latest", "default"}
_REVISION_RE = re.compile(r"^[A-Za-z0-9._-]{1,128}$")
MAX_CONFIG_BYTES = 1_000_000
# --set values for these keys stay raw strings (YAML would turn `1.0` / `yes` into non-strings).
_STRING_KEYS = {
    "model.name_or_path", "model.revision", "data.path", "data.processed_dir",
    "data.system_prompt", "train.output_dir", "train.resume_from_checkpoint",
    "eval.prompts_path", "eval.report_path",
}  # fmt: skip


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ModelConfig(_Strict):
    """Which base model to fine-tune. Both name and revision are REQUIRED (no defaults)."""

    name_or_path: str = Field(min_length=1)
    revision: str
    trust_remote_code: bool = False
    load_in_4bit: bool = False
    dtype: Literal["auto", "float32", "bfloat16", "float16"] = "auto"

    @field_validator("name_or_path", "revision")
    @classmethod
    def _not_placeholder(cls, v: str) -> str:
        if "REPLACE_WITH" in v:
            raise ValueError("replace the placeholder from configs/example.yaml with a real value")
        return v

    @field_validator("revision")
    @classmethod
    def _pinned(cls, v: str) -> str:
        if v.lower() in _FLOATING_REVISIONS or not _REVISION_RE.match(v):
            raise ValueError(
                "revision must be a pinned commit SHA or immutable tag, not a floating ref"
            )
        return v


class DataConfig(_Strict):
    path: str = "data/sample_formalize.jsonl"
    processed_dir: str = "data/processed"
    val_fraction: float = Field(default=0.1, ge=0.0, lt=1.0)
    min_chars: int = Field(default=2, ge=1)
    max_instruction_chars: int = Field(default=2000, ge=1)
    max_response_chars: int = Field(default=4000, ge=1)
    max_file_mb: int = Field(default=20, ge=1, le=1024)
    max_seq_length: int = Field(default=512, ge=8)
    system_prompt: str | None = None


class LoraSection(_Strict):
    r: int = Field(default=8, ge=1)
    alpha: int = Field(default=16, ge=1)
    dropout: float = Field(default=0.05, ge=0.0, lt=1.0)
    target_modules: list[str] | Literal["all-linear"] = "all-linear"


class TrainConfig(_Strict):
    output_dir: str = "outputs/run1"
    seed: int = 42
    epochs: float = Field(default=3.0, gt=0)
    max_steps: int = Field(default=-1, ge=-1)
    batch_size: int = Field(default=4, ge=1)
    grad_accum: int = Field(default=1, ge=1)
    learning_rate: float = Field(default=2e-4, gt=0)
    warmup_ratio: float = Field(default=0.03, ge=0.0, lt=1.0)
    weight_decay: float = Field(default=0.0, ge=0.0)
    logging_steps: int = Field(default=5, ge=1)
    eval_steps: int = Field(default=20, ge=1)
    save_steps: int = Field(default=20, ge=1)
    save_total_limit: int = Field(default=2, ge=1)
    bf16: bool = False
    fp16: bool = False
    # "auto" resumes from the newest checkpoint in output_dir if one exists.
    resume_from_checkpoint: str | None = None


class EvalConfig(_Strict):
    prompts_path: str = "data/eval_prompts.jsonl"
    max_new_tokens: int = Field(default=64, ge=1, le=1024)
    report_path: str = "eval_report.json"


class Config(_Strict):
    model: ModelConfig
    data: DataConfig = DataConfig()
    lora: LoraSection = LoraSection()
    train: TrainConfig = TrainConfig()
    eval: EvalConfig = EvalConfig()


def _apply_override(raw: dict[str, Any], item: str) -> None:
    """Apply ``a.b.c=value`` to ``raw``; the value is parsed as YAML (so 1e-4, true work)."""
    key, sep, value = item.partition("=")
    if not sep or not key:
        raise ConfigError(f"override must look like section.key=value, got {item!r}")
    parts = key.split(".")
    node = raw
    for part in parts[:-1]:
        child = node.setdefault(part, {})
        if not isinstance(child, dict):
            raise ConfigError(f"cannot override {key!r}: {part!r} is not a section")
        node = child
    if key in _STRING_KEYS:
        node[parts[-1]] = value
        return
    try:
        node[parts[-1]] = yaml.safe_load(value)
    except yaml.YAMLError as exc:
        raise ConfigError(f"cannot parse override value in {item!r}") from exc


def load_config(path: str | Path, overrides: list[str] | None = None) -> Config:
    """Load, override and validate a config. Raises ConfigError with a readable message."""
    p = Path(path)
    if not p.is_file():
        raise ConfigError(f"config file not found: {p}")
    if p.stat().st_size > MAX_CONFIG_BYTES:
        raise ConfigError(f"config file too large (> {MAX_CONFIG_BYTES} bytes)")
    try:
        raw = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
    except yaml.YAMLError as exc:
        raise ConfigError(f"invalid YAML in {p}: {exc}") from exc
    if not isinstance(raw, dict):
        raise ConfigError("config root must be a mapping")
    for item in overrides or []:
        _apply_override(raw, item)
    try:
        cfg = Config.model_validate(raw)
    except ValidationError as exc:
        raise ConfigError(f"invalid config:\n{exc}") from exc
    if cfg.train.bf16 and cfg.train.fp16:
        raise ConfigError("train.bf16 and train.fp16 are mutually exclusive")
    return cfg
