"""End-to-end smoke test on a TINY random-init model (no download, CPU, a few steps)."""

import json
from pathlib import Path

import pytest

pytest.importorskip("torch")
pytest.importorskip("trl")

import math  # noqa: E402

from lora_ft.config import Config, load_config  # noqa: E402
from lora_ft.data import load_examples, split  # noqa: E402
from lora_ft.tiny import build_tiny_model, build_tiny_tokenizer  # noqa: E402
from lora_ft.train import train_with  # noqa: E402


def tiny_cfg(out: Path, max_steps: int = 3, **train_overrides: str) -> Config:
    cfg_path = out / "cfg.yaml"
    cfg_path.write_text(
        "model:\n  name_or_path: tiny-local\n  revision: local0\n", encoding="utf-8"
    )
    overrides = [
        f"train.output_dir={out / 'run'}",
        f"train.max_steps={max_steps}",
        "train.batch_size=4",
        "train.logging_steps=1",
        "train.eval_steps=2",
        "train.save_steps=2",
        "lora.r=4",
        "lora.alpha=8",
        "data.max_seq_length=128",
        "train.learning_rate=1e-3",
    ] + [f"train.{k}={v}" for k, v in train_overrides.items()]
    return load_config(cfg_path, overrides)


@pytest.fixture(scope="module")
def tiny_world():
    ex = load_examples("data/sample_formalize.jsonl")
    tok = build_tiny_tokenizer([e.instruction + " " + e.response for e in ex])
    train, val = split(ex, 0.15, seed=42)
    return tok, train, val


def test_tiny_lora_training_saves_and_reloads_adapter(tmp_path, tiny_world):
    tok, train, val = tiny_world
    cfg = tiny_cfg(tmp_path)
    summary = train_with(cfg, build_tiny_model(tok), tok, train, val)

    assert summary["global_step"] == 3
    assert math.isfinite(summary["train_loss"])
    losses = [
        h["loss"]
        for h in json.loads((tmp_path / "run/log_history.json").read_text())
        if "loss" in h
    ]
    assert losses and all(math.isfinite(x) for x in losses)
    # LoRA must freeze the vast majority of the (tiny) model.
    assert 0 < summary["trainable_percent"] < 10.0
    print(f"TINY stand-in trainable%: {summary['trainable_percent']:.2f}")

    adapter = tmp_path / "run/adapter"
    assert (adapter / "adapter_config.json").is_file()
    assert (adapter / "adapter_model.safetensors").is_file()

    # Reload the adapter onto a fresh base with the SAME init and compare logits.
    import torch

    from lora_ft.modeling import load_adapter

    reloaded = load_adapter(build_tiny_model(tok), str(adapter))
    ids = torch.tensor([tok("hello world", add_special_tokens=False)["input_ids"]])
    out = reloaded(input_ids=ids).logits
    assert torch.isfinite(out).all()
    base_logits = build_tiny_model(tok)(input_ids=ids).logits
    assert not torch.allclose(out, base_logits)  # the adapter really changes the model


def test_resume_from_checkpoint(tmp_path, tiny_world):
    tok, train, val = tiny_world
    cfg1 = tiny_cfg(tmp_path, max_steps=2)
    train_with(cfg1, build_tiny_model(tok), tok, train, val)
    assert list((tmp_path / "run").glob("checkpoint-*"))
    cfg2 = tiny_cfg(tmp_path, max_steps=4, resume_from_checkpoint="auto")
    summary = train_with(cfg2, build_tiny_model(tok), tok, train, val)
    assert summary["resumed_from"] and summary["resumed_from"].endswith("checkpoint-2")
    assert summary["global_step"] == 4
