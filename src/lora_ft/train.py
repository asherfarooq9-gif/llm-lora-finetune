"""LoRA/QLoRA supervised fine-tuning with TRL's SFTTrainer.

``train_with`` takes an already-built model + tokenizer so tests can inject a tiny local
model; ``run_training`` is the real entry point that loads the pinned base model.
"""

from __future__ import annotations

import json
import platform
from pathlib import Path
from typing import Any

import peft
import torch
import transformers
import trl
from datasets import Dataset
from transformers import set_seed
from transformers.trainer_utils import get_last_checkpoint
from trl import SFTConfig, SFTTrainer

from .config import Config
from .data import Example, PrepReport, prepare, write_jsonl
from .errors import ConfigError, DataError
from .modeling import build_lora_config, load_base_model, load_tokenizer, trainable_parameters
from .templating import filter_by_tokens, require_chat_template, to_prompt_completion


def _dataset(examples: list[Example], system: str | None) -> Dataset:
    return Dataset.from_list([to_prompt_completion(e, system) for e in examples])


def resolve_resume(cfg: Config) -> str | None:
    """'auto' -> newest checkpoint in output_dir (or None on a fresh run)."""
    value = cfg.train.resume_from_checkpoint
    if value is None:
        return None
    if value == "auto":
        out = Path(cfg.train.output_dir)
        return get_last_checkpoint(str(out)) if out.is_dir() else None
    if not Path(value).is_dir():
        raise ConfigError(f"resume_from_checkpoint not found: {value}")
    return value


def build_sft_config(cfg: Config, has_eval: bool) -> SFTConfig:
    t = cfg.train
    return SFTConfig(
        output_dir=t.output_dir,
        seed=t.seed,
        data_seed=t.seed,
        num_train_epochs=t.epochs,
        max_steps=t.max_steps,
        per_device_train_batch_size=t.batch_size,
        per_device_eval_batch_size=t.batch_size,
        gradient_accumulation_steps=t.grad_accum,
        learning_rate=t.learning_rate,
        warmup_steps=t.warmup_ratio,  # transformers 5: float in [0,1) = ratio of total steps
        weight_decay=t.weight_decay,
        logging_steps=t.logging_steps,
        eval_strategy="steps" if has_eval else "no",
        eval_steps=t.eval_steps,
        save_strategy="steps",
        save_steps=t.save_steps,
        save_total_limit=t.save_total_limit,
        bf16=t.bf16,
        fp16=t.fp16,
        report_to="none",
        max_length=cfg.data.max_seq_length,
        completion_only_loss=True,
    )


def train_with(
    cfg: Config,
    model: Any,
    tokenizer: Any,
    train: list[Example],
    val: list[Example],
) -> dict[str, Any]:
    """Run SFT with LoRA on the given model. Returns a JSON-serialisable run summary."""
    require_chat_template(tokenizer)
    system = cfg.data.system_prompt
    train, n_long_train = filter_by_tokens(tokenizer, train, cfg.data.max_seq_length, system)
    val, n_long_val = filter_by_tokens(tokenizer, val, cfg.data.max_seq_length, system)
    if not train:
        raise DataError("no training examples fit within data.max_seq_length")
    set_seed(cfg.train.seed)
    trainer = SFTTrainer(
        model=model,
        args=build_sft_config(cfg, has_eval=bool(val)),
        train_dataset=_dataset(train, system),
        eval_dataset=_dataset(val, system) if val else None,
        processing_class=tokenizer,
        peft_config=build_lora_config(cfg.lora),
    )
    trainable, total = trainable_parameters(trainer.model)
    resume = resolve_resume(cfg)
    result = trainer.train(resume_from_checkpoint=resume)
    out = Path(cfg.train.output_dir)
    adapter_dir = out / "adapter"
    trainer.save_model(str(adapter_dir))
    tokenizer.save_pretrained(str(adapter_dir))
    (out / "log_history.json").write_text(
        json.dumps(trainer.state.log_history, indent=2), encoding="utf-8"
    )
    summary: dict[str, Any] = {
        "trainable_params": trainable,
        "total_params": total,
        "trainable_percent": 100.0 * trainable / total,
        "train_examples": len(train),
        "val_examples": len(val),
        "dropped_over_max_seq_length": n_long_train + n_long_val,
        "global_step": int(trainer.state.global_step),
        "train_loss": float(result.training_loss),
        "resumed_from": resume,
        "versions": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "peft": peft.__version__,
            "trl": trl.__version__,
        },
        "adapter_dir": str(adapter_dir),
    }
    (out / "run_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def prepare_and_save(cfg: Config) -> tuple[list[Example], list[Example], PrepReport]:
    train, val, report = prepare(cfg.data, cfg.train.seed)
    out = Path(cfg.data.processed_dir)
    write_jsonl(train, out / "train.jsonl")
    write_jsonl(val, out / "val.jsonl")
    return train, val, report


def run_training(cfg: Config) -> dict[str, Any]:
    """Real entry point: prepare data, load the pinned base model, train, save the adapter."""
    train, val, _ = prepare_and_save(cfg)
    tokenizer = load_tokenizer(cfg.model)
    model = load_base_model(cfg.model)
    return train_with(cfg, model, tokenizer, train, val)
