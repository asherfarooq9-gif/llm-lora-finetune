import json
import math

import pytest

pytest.importorskip("torch")
pytest.importorskip("trl")

import torch  # noqa: E402
from peft import get_peft_model  # noqa: E402

from lora_ft.cli import main  # noqa: E402
from lora_ft.config import load_config  # noqa: E402
from lora_ft.data import Example, load_examples  # noqa: E402
from lora_ft.errors import ConfigError, DataError  # noqa: E402
from lora_ft.evaluate import (  # noqa: E402
    check_format,
    evaluate,
    load_eval_prompts,
    perplexity,
    write_report,
)
from lora_ft.infer import generate_text  # noqa: E402
from lora_ft.merge import check_output_dir, merge_and_save  # noqa: E402
from lora_ft.modeling import build_lora_config, trainable_parameters  # noqa: E402
from lora_ft.tiny import build_tiny_model, build_tiny_tokenizer  # noqa: E402

PLACEHOLDERS = ["model.name_or_path=tiny", "model.revision=local0"]


@pytest.fixture(scope="module")
def world():
    ex = load_examples("data/sample_formalize.jsonl")
    tok = build_tiny_tokenizer([e.instruction + " " + e.response for e in ex])
    cfg = load_config(
        "configs/example.yaml", [*PLACEHOLDERS, "data.max_seq_length=128", "eval.max_new_tokens=8"]
    )
    peft_model = get_peft_model(
        build_tiny_model(tok), build_lora_config(cfg.lora.model_copy(update={"r": 4}))
    )
    return cfg, tok, peft_model, ex[:6]


def test_check_format_rules():
    rules = {
        "single_line": True,
        "ends_with_punctuation": True,
        "forbidden_substrings": ["LOL"],
        "max_words": 3,
    }
    assert check_format("Fine.", rules) == []
    assert check_format("", rules) == ["empty_output"]
    assert check_format("   ", rules) == ["empty_output"]
    got = check_format("a lol\nb c d", rules)
    assert set(got) == {"single_line", "ends_with_punctuation", "forbidden:LOL", "max_words"}


def test_forbidden_words_match_whole_words_only():
    rules = {"forbidden_substrings": ["u", "tonite", "gonna go"]}
    assert check_format("Would you like to join us tonight?", rules) == []
    assert check_format("Are u coming?", rules) == ["forbidden:u"]
    assert check_format("Is it TONITE!", rules) == ["forbidden:tonite"]
    assert check_format("We are gonna  go.", rules) == ["forbidden:gonna go"]


@pytest.mark.parametrize(
    "rules",
    [
        {"forbidden_substrings": "lol"},
        {"forbidden_substrings": [""]},
        {"max_words": "thirty"},
        {"max_words": 0},
        {"single_line": "yes"},
    ],
)
def test_rule_types_validated_up_front(tmp_path, rules):
    p = tmp_path / "r.jsonl"
    p.write_text(json.dumps({"prompt": "x", "rules": rules}) + "\n", encoding="utf-8")
    with pytest.raises(DataError):
        load_eval_prompts(p)


def test_load_eval_prompts_validation(tmp_path):
    assert len(load_eval_prompts("data/eval_prompts.jsonl")) == 6
    bad = tmp_path / "b.jsonl"
    bad.write_text('{"prompt": "x", "rules": {"bogus": 1}}\n', encoding="utf-8")
    with pytest.raises(DataError, match="rules"):
        load_eval_prompts(bad)
    empty = tmp_path / "e.jsonl"
    empty.write_text("", encoding="utf-8")
    with pytest.raises(DataError, match="empty"):
        load_eval_prompts(empty)


def test_perplexity_finite_and_empty_val_rejected(world):
    cfg, tok, model, val = world
    ppl = perplexity(model, tok, val, None, 128)
    assert math.isfinite(ppl) and ppl > 1.0
    with pytest.raises(DataError, match="no completion tokens"):
        perplexity(model, tok, [], None, 128)


def test_untrained_adapter_is_identity_so_before_equals_after(world):
    """LoRA B starts at zero, so an untrained adapter must not change anything: a sanity
    check that disable_adapter really toggles the same weights we evaluate."""
    cfg, tok, model, val = world
    rep = evaluate(cfg, model, tok, val)
    assert rep["val_perplexity_before"] == pytest.approx(rep["val_perplexity_after"], rel=1e-4)
    assert rep["n_prompts"] == 6
    assert all(r["before"] == r["after"] for r in rep["generations"])


def test_write_report_confines_path(world, tmp_path):
    cfg, *_ = world
    cfg = cfg.model_copy(deep=True)
    cfg.train.output_dir = str(tmp_path / "o")
    path = write_report(cfg, {"a": 1})
    assert json.loads(path.read_text()) == {"a": 1}
    cfg.eval.report_path = "../evil.json"
    with pytest.raises(ConfigError):
        write_report(cfg, {})


def test_generate_text_validates_input(world):
    cfg, tok, model, _ = world
    assert isinstance(generate_text(model, tok, "rewrite this", max_new_tokens=4), str)
    with pytest.raises(DataError, match="empty"):
        generate_text(model, tok, "  ")
    with pytest.raises(DataError, match="longer"):
        generate_text(model, tok, "x" * 50, max_instruction_chars=10)


def test_merge_matches_adapter_logits_and_refuses_nonempty_dir(tmp_path):
    ex = [Example("rewrite the sentence", "hello there")]
    tok = build_tiny_tokenizer([ex[0].instruction + " " + ex[0].response])
    cfg = load_config("configs/example.yaml", PLACEHOLDERS)
    model = get_peft_model(build_tiny_model(tok), build_lora_config(cfg.lora))
    for p in model.parameters():  # make the adapter non-trivial
        if p.requires_grad:
            torch.nn.init.normal_(p, std=0.1)
    ids = torch.tensor([tok("rewrite the sentence", add_special_tokens=False)["input_ids"]])
    model.eval()  # LoRA dropout is active in train mode
    expected = model(input_ids=ids).logits.detach()
    out = merge_and_save(model, tok, tmp_path / "merged")
    assert (out / "model.safetensors").is_file()
    from transformers import AutoModelForCausalLM

    merged = AutoModelForCausalLM.from_pretrained(str(out))  # nosec B615 - local dir
    assert torch.allclose(merged(input_ids=ids).logits, expected, atol=1e-4)
    with pytest.raises(ConfigError, match="new or empty"):
        check_output_dir(out)


def test_trainable_parameters_fraction(world):
    _, _, model, _ = world
    trainable, total = trainable_parameters(model)
    assert 0 < trainable / total < 0.10


def test_cli_errors_are_clean(tmp_path, capsys):
    assert main(["train", "--config", str(tmp_path / "missing.yaml")]) == 2
    assert "config file not found" in capsys.readouterr().err
    bad = tmp_path / "c.yaml"
    bad.write_text("model:\n  name_or_path: x\n  revision: main\n", encoding="utf-8")
    assert main(["prepare", "--config", str(bad)]) == 2


def test_cli_prepare_writes_splits(tmp_path, capsys):
    cfg = tmp_path / "c.yaml"
    cfg.write_text("model:\n  name_or_path: x\n  revision: abc123\n", encoding="utf-8")
    rc = main(["prepare", "--config", str(cfg), "--set", f"data.processed_dir={tmp_path / 'p'}"])
    assert rc == 0
    assert (tmp_path / "p/train.jsonl").is_file() and (tmp_path / "p/val.jsonl").is_file()
    assert json.loads(capsys.readouterr().out)["read"] == 50


def test_cli_smoke_runs_offline(capsys):
    assert main(["smoke"]) == 0
    out = capsys.readouterr().out
    summary = json.loads(out[out.index('{\n  "trainable_params"') :])
    assert math.isfinite(summary["train_loss"]) and summary["trainable_percent"] < 10
