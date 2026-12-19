"""``lora-ft smoke``: whole pipeline on a tiny random-init model, offline, CPU, seconds.

Proves the code paths run; the generated text is meaningless and the numbers it prints
are NOT results of any real model.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from .config import load_config
from .data import load_examples, split
from .evaluate import evaluate, write_report
from .modeling import load_adapter
from .tiny import build_tiny_model, build_tiny_tokenizer
from .train import train_with


def run_smoke(workdir: Path, data_dir: str = "data") -> dict[str, Any]:
    cfg_path = workdir / "smoke.yaml"
    cfg_path.write_text(
        "model:\n  name_or_path: tiny-local-random-init\n  revision: local0\n", encoding="utf-8"
    )
    cfg = load_config(
        cfg_path,
        [
            f"train.output_dir={workdir / 'run'}",
            "train.max_steps=3",
            "train.logging_steps=1",
            "train.eval_steps=3",
            "train.save_steps=3",
            "train.learning_rate=1e-3",
            "lora.r=4",
            "lora.alpha=8",
            "data.max_seq_length=128",
            "eval.max_new_tokens=16",
            f"eval.prompts_path={Path(data_dir) / 'eval_prompts.jsonl'}",
        ],
    )
    examples = load_examples(Path(data_dir) / "sample_formalize.jsonl")
    tok = build_tiny_tokenizer([e.instruction + " " + e.response for e in examples])
    train, val = split(examples, 0.15, cfg.train.seed)
    summary = train_with(cfg, build_tiny_model(tok), tok, train, val)
    peft_model = load_adapter(build_tiny_model(tok), summary["adapter_dir"])
    report = evaluate(cfg, peft_model, tok, val)
    summary["eval_report"] = str(write_report(cfg, report))
    summary["note"] = "TINY random-init stand-in; numbers are not model results; temp files deleted"
    return summary
