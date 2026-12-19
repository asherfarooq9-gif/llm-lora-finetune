from pathlib import Path

import pytest

from lora_ft.config import load_config
from lora_ft.errors import ConfigError

BASE = "model:\n  name_or_path: some/model\n  revision: abc123def\n"


def write(tmp_path: Path, text: str) -> Path:
    p = tmp_path / "c.yaml"
    p.write_text(text, encoding="utf-8")
    return p


def test_valid_config_and_defaults(tmp_path):
    cfg = load_config(write(tmp_path, BASE))
    assert cfg.model.revision == "abc123def" and cfg.train.seed == 42
    assert cfg.model.trust_remote_code is False


def test_model_and_revision_required(tmp_path):
    with pytest.raises(ConfigError):
        load_config(write(tmp_path, "train:\n  seed: 1\n"))
    with pytest.raises(ConfigError):
        load_config(write(tmp_path, "model:\n  name_or_path: x\n"))


@pytest.mark.parametrize("rev", ["main", "MASTER", "HEAD", "bad rev", "a/b"])
def test_floating_or_malformed_revision_rejected(tmp_path, rev):
    with pytest.raises(ConfigError):
        load_config(write(tmp_path, f"model:\n  name_or_path: x\n  revision: '{rev}'\n"))


def test_unknown_key_rejected(tmp_path):
    with pytest.raises(ConfigError):
        load_config(write(tmp_path, BASE + "train:\n  learning_rat: 1\n"))


def test_overrides_parse_yaml_values(tmp_path):
    cfg = load_config(
        write(tmp_path, BASE), ["train.learning_rate=1e-4", "train.bf16=true", "lora.r=4"]
    )
    assert cfg.train.learning_rate == 1e-4 and cfg.train.bf16 is True and cfg.lora.r == 4


def test_bad_overrides(tmp_path):
    p = write(tmp_path, BASE)
    with pytest.raises(ConfigError, match="section.key=value"):
        load_config(p, ["nonsense"])
    with pytest.raises(ConfigError):
        load_config(p, ["train.epochs=-1"])
    with pytest.raises(ConfigError, match="not a section"):
        load_config(p, ["model.revision.x=1"])


def test_bf16_fp16_exclusive(tmp_path):
    with pytest.raises(ConfigError, match="mutually exclusive"):
        load_config(write(tmp_path, BASE), ["train.bf16=true", "train.fp16=true"])


def test_missing_bad_yaml_and_non_mapping(tmp_path):
    with pytest.raises(ConfigError, match="not found"):
        load_config(tmp_path / "x.yaml")
    with pytest.raises(ConfigError, match="invalid YAML"):
        load_config(write(tmp_path, "a: [unclosed"))
    with pytest.raises(ConfigError, match="mapping"):
        load_config(write(tmp_path, "- 1\n- 2\n"))


def test_shipped_example_placeholders_fail_loudly_until_replaced():
    with pytest.raises(ConfigError, match="placeholder"):
        load_config("configs/example.yaml")
    cfg = load_config(
        "configs/example.yaml", ["model.name_or_path=a/b", "model.revision=abc123def"]
    )
    assert cfg.model.revision == "abc123def"


def test_string_fields_are_not_yaml_coerced(tmp_path):
    cfg = load_config(write(tmp_path, BASE), ["model.revision=1.0", "train.output_dir=yes"])
    assert cfg.model.revision == "1.0" and cfg.train.output_dir == "yes"
