"""Evaluation: validation perplexity + before/after generations with an exact-format checker.

"Before" = the same model with the LoRA adapter disabled (``disable_adapter``), so both
sides share weights, tokenizer and decoding settings. This script prints raw counts and
perplexities; it makes no claim about quality beyond what it measures.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from .config import Config
from .data import Example, read_jsonl
from .errors import ConfigError, DataError
from .infer import generate_text
from .templating import encode_example

RULE_KEYS = {"single_line", "ends_with_punctuation", "forbidden_substrings", "max_words"}
_PUNCT = ".!?"


def load_eval_prompts(path: str | Path) -> list[dict[str, Any]]:
    """Validate the fixed prompt set: {"prompt": str, "rules": {...}}."""
    out: list[dict[str, Any]] = []
    for i, row in enumerate(read_jsonl(path), start=1):
        if set(row) - {"prompt", "rules"} or not isinstance(row.get("prompt"), str):
            raise DataError(f"eval prompt {i}: expected keys 'prompt' (str) and optional 'rules'")
        rules = row.get("rules", {})
        if not isinstance(rules, dict) or set(rules) - RULE_KEYS:
            raise DataError(f"eval prompt {i}: rules must use only {sorted(RULE_KEYS)}")
        _validate_rule_types(i, rules)
        out.append({"prompt": row["prompt"], "rules": rules})
    if not out:
        raise DataError("eval prompt file is empty")
    return out


def _validate_rule_types(i: int, rules: dict[str, Any]) -> None:
    """Typos like a string for forbidden_substrings must fail before any slow work starts."""
    for key in ("single_line", "ends_with_punctuation"):
        if key in rules and not isinstance(rules[key], bool):
            raise DataError(f"eval prompt {i}: {key} must be true/false")
    words = rules.get("forbidden_substrings", [])
    if not isinstance(words, list) or not all(isinstance(w, str) and w.strip() for w in words):
        raise DataError(
            f"eval prompt {i}: forbidden_substrings must be a list of non-empty strings"
        )
    mw = rules.get("max_words")
    if mw is not None and (isinstance(mw, bool) or not isinstance(mw, int) or mw < 1):
        raise DataError(f"eval prompt {i}: max_words must be an integer >= 1")


def _words(text: str) -> str:
    """Lower-cased text as space-separated alphanumeric words (linear scan, no regex)."""
    out: list[str] = []
    for ch in text.casefold():
        out.append(ch if ch.isalnum() else " ")
    return " " + " ".join("".join(out).split()) + " "


def check_format(text: str, rules: dict[str, Any]) -> list[str]:
    """Return the list of violated rules (empty list = passes). Empty output always fails."""
    failures: list[str] = []
    if not text.strip():
        return ["empty_output"]
    if rules.get("single_line") and "\n" in text.strip():
        failures.append("single_line")
    if rules.get("ends_with_punctuation") and text.strip()[-1] not in _PUNCT:
        failures.append("ends_with_punctuation")
    # Whole-word match: forbidding the slang word "u" must not flag "you".
    padded = _words(text)
    for bad in rules.get("forbidden_substrings", []):
        if _words(str(bad)) in padded:
            failures.append(f"forbidden:{bad}")
    max_words = rules.get("max_words")
    if max_words is not None and len(text.split()) > int(max_words):
        failures.append("max_words")
    return failures


@torch.no_grad()
def perplexity(
    model: Any, tokenizer: Any, examples: list[Example], system: str | None, max_len: int
) -> float:
    """exp(mean negative log-likelihood) over COMPLETION tokens only (same masking as training)."""
    total_nll = 0.0
    total_tokens = 0
    model.eval()
    for ex in examples:
        enc = encode_example(tokenizer, ex, system)
        ids = torch.tensor([enc.input_ids[:max_len]], device=model.device)
        labels = torch.tensor(enc.labels[:max_len], device=model.device)
        logits = model(input_ids=ids).logits[0, :-1]
        targets = labels[1:]
        mask = targets != -100
        if mask.any():
            nll = F.cross_entropy(logits[mask].float(), targets[mask], reduction="sum")
            total_nll += float(nll)
            total_tokens += int(mask.sum())
    if total_tokens == 0:
        raise DataError("no completion tokens to evaluate (is the validation set empty?)")
    return math.exp(total_nll / total_tokens)


def _generate_all(
    model: Any, tokenizer: Any, prompts: list[dict[str, Any]], cfg: Config
) -> list[str]:
    return [
        generate_text(
            model,
            tokenizer,
            p["prompt"],
            cfg.data.system_prompt,
            cfg.eval.max_new_tokens,
            cfg.data.max_instruction_chars,
        )
        for p in prompts
    ]


def evaluate(cfg: Config, peft_model: Any, tokenizer: Any, val: list[Example]) -> dict[str, Any]:
    """Compare base (adapter disabled) vs tuned on val perplexity and the fixed prompt set."""
    prompts = load_eval_prompts(cfg.eval.prompts_path)
    max_len = cfg.data.max_seq_length
    system = cfg.data.system_prompt
    with peft_model.disable_adapter():
        ppl_base = perplexity(peft_model, tokenizer, val, system, max_len) if val else None
        before = _generate_all(peft_model, tokenizer, prompts, cfg)
    ppl_tuned = perplexity(peft_model, tokenizer, val, system, max_len) if val else None
    after = _generate_all(peft_model, tokenizer, prompts, cfg)

    rows = []
    for p, b, a in zip(prompts, before, after, strict=True):
        rows.append(
            {
                "prompt": p["prompt"],
                "before": b,
                "after": a,
                "before_format_failures": check_format(b, p["rules"]),
                "after_format_failures": check_format(a, p["rules"]),
            }
        )
    return {
        "val_examples": len(val),
        "val_perplexity_before": ppl_base,
        "val_perplexity_after": ppl_tuned,
        "format_pass_before": sum(not r["before_format_failures"] for r in rows),
        "format_pass_after": sum(not r["after_format_failures"] for r in rows),
        "n_prompts": len(rows),
        "generations": rows,
    }


def write_report(cfg: Config, report: dict[str, Any]) -> Path:
    """Write the report inside train.output_dir; report_path must be a bare file name."""
    name = cfg.eval.report_path
    if Path(name).name != name or name in {"", ".", ".."}:
        raise ConfigError("eval.report_path must be a plain file name (no directories)")
    out = Path(cfg.train.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    path = out / name
    path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return path
