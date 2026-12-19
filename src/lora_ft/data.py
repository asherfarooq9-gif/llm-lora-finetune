"""Dataset preparation: validate -> clean -> dedup -> length filter -> split -> leakage check.

Design notes:
* Every step is deterministic: no global RNG, the split uses a hash of (seed, prompt).
* Dedup and the leakage check use the SAME prompt key, so "no duplicate prompts across
  splits" holds by construction and is then re-verified independently.
* All parsing is linear (no regexes on untrusted text).
"""

from __future__ import annotations

import hashlib
import json
import unicodedata
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from .config import DataConfig
from .errors import DataError

ALLOWED_KEYS = frozenset({"instruction", "response"})
MAX_ROWS = 1_000_000


@dataclass(frozen=True)
class Example:
    instruction: str
    response: str


@dataclass
class PrepReport:
    """Counts only. Nothing here is a quality metric."""

    read: int = 0
    dropped_duplicate_prompt: int = 0
    dropped_too_short: int = 0
    dropped_too_long: int = 0
    train: int = 0
    val: int = 0


def prompt_key(instruction: str) -> str:
    """Canonical prompt identity: NFKC, casefold, whitespace collapsed."""
    return " ".join(unicodedata.normalize("NFKC", instruction).casefold().split())


def _has_bad_control_chars(text: str) -> bool:
    return any(unicodedata.category(c) == "Cc" and c not in "\n\t" for c in text)


def read_jsonl(path: str | Path, max_file_mb: int = 20) -> list[dict[str, Any]]:
    """Read JSONL with size/row limits. Errors carry the 1-based line number."""
    p = Path(path)
    if not p.is_file():
        raise DataError(f"dataset not found: {p}")
    if p.stat().st_size > max_file_mb * 1024 * 1024:
        raise DataError(f"dataset larger than {max_file_mb} MB: {p}")
    rows: list[dict[str, Any]] = []
    with p.open(encoding="utf-8") as fh:
        for n, line in enumerate(fh, start=1):
            if not line.strip():
                continue
            if len(rows) >= MAX_ROWS:
                raise DataError(f"too many rows (> {MAX_ROWS})")
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as exc:
                raise DataError(f"line {n}: invalid JSON ({exc.msg})") from exc
            if not isinstance(obj, dict):
                raise DataError(f"line {n}: expected a JSON object")
            rows.append(obj)
    return rows


def validate_rows(rows: list[dict[str, Any]]) -> list[Example]:
    """Schema check: exactly {instruction, response}, both non-empty strings, no control chars."""
    out: list[Example] = []
    for i, row in enumerate(rows, start=1):
        extra = set(row) - ALLOWED_KEYS
        if extra:
            raise DataError(f"row {i}: unexpected keys {sorted(extra)}")
        for key in ALLOWED_KEYS:
            val = row.get(key)
            if not isinstance(val, str):
                raise DataError(f"row {i}: {key!r} must be a string")
            if _has_bad_control_chars(val):
                raise DataError(f"row {i}: {key!r} contains control characters")
        out.append(Example(row["instruction"].strip(), row["response"].strip()))
    return out


def dedup(examples: list[Example]) -> tuple[list[Example], int]:
    """Keep the first occurrence of each prompt (conflicting answers to one prompt are dropped)."""
    seen: set[str] = set()
    kept: list[Example] = []
    for ex in examples:
        key = prompt_key(ex.instruction)
        if key in seen:
            continue
        seen.add(key)
        kept.append(ex)
    return kept, len(examples) - len(kept)


def filter_length(examples: list[Example], cfg: DataConfig) -> tuple[list[Example], int, int]:
    """Drop too-short and too-long rows. Returns (kept, n_short, n_long)."""
    kept: list[Example] = []
    short = long_ = 0
    for ex in examples:
        if len(ex.instruction) < cfg.min_chars or len(ex.response) < cfg.min_chars:
            short += 1
        elif (
            len(ex.instruction) > cfg.max_instruction_chars
            or len(ex.response) > cfg.max_response_chars
        ):
            long_ += 1
        else:
            kept.append(ex)
    return kept, short, long_


def split(
    examples: list[Example], val_fraction: float, seed: int
) -> tuple[list[Example], list[Example]]:
    """Deterministic split. Rows are ranked by sha256(seed|prompt_key), not by file order,
    so inserting a row elsewhere in the file does not reshuffle the other rows' assignment.
    """
    if len(examples) < 2:
        raise DataError("need at least 2 examples after filtering to make a train/val split")
    ranked = sorted(
        examples,
        key=lambda e: hashlib.sha256(f"{seed}|{prompt_key(e.instruction)}".encode()).hexdigest(),
    )
    n_val = round(len(ranked) * val_fraction)
    if val_fraction > 0:
        n_val = max(1, n_val)
    n_val = min(n_val, len(ranked) - 1)  # train must never be empty
    return ranked[n_val:], ranked[:n_val]


def check_leakage(train: list[Example], val: list[Example]) -> None:
    """Fail closed if any prompt appears in both splits."""
    overlap = {prompt_key(e.instruction) for e in train} & {prompt_key(e.instruction) for e in val}
    if overlap:
        raise DataError(f"{len(overlap)} prompt(s) appear in both train and val")


def prepare(cfg: DataConfig, seed: int) -> tuple[list[Example], list[Example], PrepReport]:
    """Run the full pipeline in memory."""
    rows = read_jsonl(cfg.path, cfg.max_file_mb)
    report = PrepReport(read=len(rows))
    examples = validate_rows(rows)
    # Length filter FIRST: otherwise a valid second copy of a prompt could be dropped as a
    # duplicate of an invalid first copy, losing the prompt entirely.
    examples, report.dropped_too_short, report.dropped_too_long = filter_length(examples, cfg)
    examples, report.dropped_duplicate_prompt = dedup(examples)
    train, val = split(examples, cfg.val_fraction, seed)
    check_leakage(train, val)
    report.train, report.val = len(train), len(val)
    return train, val, report


def write_jsonl(examples: list[Example], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for ex in examples:
            fh.write(json.dumps(asdict(ex), ensure_ascii=False) + "\n")


def load_examples(path: str | Path) -> list[Example]:
    """Load an already-prepared split file (re-validated, since files can be edited)."""
    return validate_rows(read_jsonl(path))
