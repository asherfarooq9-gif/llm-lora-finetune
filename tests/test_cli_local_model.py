"""Drive the REAL CLI paths (HF loading code included) against a tiny model saved to a local
directory. Loading from a local path needs no network; this is still a random-init stand-in."""

import json
import math

import pytest

pytest.importorskip("torch")
pytest.importorskip("trl")

from lora_ft.cli import main  # noqa: E402
from lora_ft.data import load_examples  # noqa: E402
from lora_ft.tiny import build_tiny_model, build_tiny_tokenizer  # noqa: E402


@pytest.fixture(scope="module")
def project(tmp_path_factory):
    root = tmp_path_factory.mktemp("proj")
    ex = load_examples("data/sample_formalize.jsonl")
    tok = build_tiny_tokenizer([e.instruction + " " + e.response for e in ex])
    model_dir = root / "tiny_model"
    build_tiny_model(tok).save_pretrained(str(model_dir))
    tok.save_pretrained(str(model_dir))
    cfg = root / "cfg.yaml"
    cfg.write_text(
        f"""
model: {{name_or_path: {model_dir}, revision: local0}}
data: {{processed_dir: {root / "processed"}, max_seq_length: 128, val_fraction: 0.15}}
lora: {{r: 4, alpha: 8}}
train: {{output_dir: {root / "run"}, max_steps: 3, batch_size: 4, logging_steps: 1,
  eval_steps: 3, save_steps: 3, learning_rate: 1.0e-3}}
eval: {{max_new_tokens: 8}}
""",
        encoding="utf-8",
    )
    return root, cfg


def test_train_evaluate_infer_merge_via_cli(project, capsys):
    root, cfg = project
    assert main(["train", "--config", str(cfg)]) == 0
    out = capsys.readouterr().out
    summary = json.loads(out[out.index('{\n  "trainable_params"') :])
    assert math.isfinite(summary["train_loss"]) and summary["global_step"] == 3

    assert main(["evaluate", "--config", str(cfg)]) == 0
    report = json.loads((root / "run/eval_report.json").read_text(encoding="utf-8"))
    assert report["n_prompts"] == 6 and math.isfinite(report["val_perplexity_after"])

    assert main(["infer", "--config", str(cfg), "--prompt", "Rewrite: hi"]) == 0
    assert main(["merge", "--config", str(cfg), "--out", str(root / "merged")]) == 0
    assert (root / "merged/model.safetensors").is_file()
    # Second merge into the now non-empty dir must fail closed with exit code 2.
    assert main(["merge", "--config", str(cfg), "--out", str(root / "merged")]) == 2
