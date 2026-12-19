import pytest

from conftest import make_rows
from lora_ft.config import DataConfig
from lora_ft.data import (
    Example,
    check_leakage,
    dedup,
    filter_length,
    prepare,
    prompt_key,
    read_jsonl,
    split,
    validate_rows,
)
from lora_ft.errors import DataError


def test_validate_rejects_missing_wrong_type_extra_and_control_chars():
    with pytest.raises(DataError, match="'response' must be a string"):
        validate_rows([{"instruction": "a"}])
    with pytest.raises(DataError, match="must be a string"):
        validate_rows([{"instruction": 1, "response": "x"}])
    with pytest.raises(DataError, match="unexpected keys"):
        validate_rows([{"instruction": "a", "response": "b", "extra": 1}])
    with pytest.raises(DataError, match="control characters"):
        validate_rows([{"instruction": "a\x00", "response": "b"}])


def test_validate_strips_and_keeps_newlines():
    out = validate_rows([{"instruction": "  a\nb ", "response": " c "}])
    assert out == [Example("a\nb", "c")]


def test_read_jsonl_errors(tmp_path, write_jsonl):
    with pytest.raises(DataError, match="not found"):
        read_jsonl(tmp_path / "nope.jsonl")
    bad = tmp_path / "bad.jsonl"
    bad.write_text('{"a": 1}\n{oops\n', encoding="utf-8")
    with pytest.raises(DataError, match="line 2"):
        read_jsonl(bad)
    arr = tmp_path / "arr.jsonl"
    arr.write_text("[1,2]\n", encoding="utf-8")
    with pytest.raises(DataError, match="JSON object"):
        read_jsonl(arr)


def test_read_jsonl_size_limit(tmp_path):
    p = tmp_path / "big.jsonl"
    p.write_text("x" * (2 * 1024 * 1024), encoding="utf-8")
    with pytest.raises(DataError, match="larger than 1 MB"):
        read_jsonl(p, max_file_mb=1)


def test_read_jsonl_skips_blank_lines(tmp_path):
    p = tmp_path / "b.jsonl"
    p.write_text('\n{"instruction":"a","response":"b"}\n\n', encoding="utf-8")
    assert len(read_jsonl(p)) == 1


def test_dedup_is_case_whitespace_and_unicode_insensitive():
    exs = [
        Example("Hello  World", "1"),
        Example("hello world", "2"),
        Example("ＨＥＬＬＯ world", "3"),  # fullwidth, NFKC-equal
        Example("other", "4"),
    ]
    kept, dropped = dedup(exs)
    assert [e.response for e in kept] == ["1", "4"]
    assert dropped == 2


def test_filter_length():
    cfg = DataConfig(min_chars=2, max_instruction_chars=5, max_response_chars=5)
    exs = [
        Example("ok", "ok"),
        Example("a", "ok"),
        Example("toolong", "ok"),
        Example("ok", "toolong"),
    ]
    kept, short, long_ = filter_length(exs, cfg)
    assert kept == [Example("ok", "ok")]
    assert (short, long_) == (1, 2)


def test_valid_duplicate_survives_when_first_copy_is_too_long(write_jsonl):
    rows = [
        {"instruction": "same prompt", "response": "x" * 50},
        {"instruction": "same prompt", "response": "fine"},
    ] + make_rows(5)
    cfg = DataConfig(path=str(write_jsonl(rows)), max_response_chars=20)
    train, val, rep = prepare(cfg, seed=1)
    assert rep.dropped_too_long == 1 and rep.dropped_duplicate_prompt == 0
    assert "same prompt" in {e.instruction for e in train + val}


def test_split_deterministic_disjoint_and_stable_under_reorder():
    exs = [Example(f"p{i}", "r") for i in range(40)]
    t1, v1 = split(exs, 0.25, seed=1)
    t2, v2 = split(list(reversed(exs)), 0.25, seed=1)
    assert set(v1) == set(v2) and len(v1) == 10
    assert not set(t1) & set(v1)
    assert len(t1) + len(v1) == 40
    _, v3 = split(exs, 0.25, seed=2)
    assert set(v3) != set(v1)


def test_split_edge_cases():
    with pytest.raises(DataError, match="at least 2"):
        split([Example("a", "b")], 0.5, 0)
    t, v = split([Example("a", "b"), Example("c", "d")], 0.99, 0)
    assert len(t) == 1 and len(v) == 1  # train never empty
    t, v = split([Example("a", "b"), Example("c", "d")], 0.0, 0)
    assert len(v) == 0


def test_leakage_check_detects_overlap():
    check_leakage([Example("a", "1")], [Example("b", "2")])
    with pytest.raises(DataError, match="both train and val"):
        check_leakage([Example("Hello", "1")], [Example(" hello ", "2")])


def test_prepare_end_to_end_no_leakage(write_jsonl):
    rows = make_rows(30) + [
        {"instruction": "REWRITE formally:  sentence number 3", "response": "dup"}
    ]
    cfg = DataConfig(path=str(write_jsonl(rows)), val_fraction=0.2)
    train, val, rep = prepare(cfg, seed=7)
    assert rep.read == 31 and rep.dropped_duplicate_prompt == 1
    assert rep.train == len(train) == 24 and rep.val == len(val) == 6
    assert not {prompt_key(e.instruction) for e in train} & {prompt_key(e.instruction) for e in val}


def test_shipped_sample_dataset_is_valid():
    cfg = DataConfig()
    train, val, rep = prepare(cfg, seed=42)
    assert rep.read == 50 and rep.dropped_duplicate_prompt == 0
    assert len(train) + len(val) == 50


def test_eval_prompts_not_in_training_data():
    train_keys = {prompt_key(r["instruction"]) for r in read_jsonl("data/sample_formalize.jsonl")}
    for r in read_jsonl("data/eval_prompts.jsonl"):
        assert prompt_key(r["prompt"]) not in train_keys
