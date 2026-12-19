import json
from pathlib import Path

import pytest


@pytest.fixture
def write_jsonl(tmp_path: Path):
    def _write(rows: list, name: str = "d.jsonl") -> Path:
        p = tmp_path / name
        p.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
        return p

    return _write


def make_rows(n: int) -> list[dict[str, str]]:
    return [
        {"instruction": f"Rewrite formally: sentence number {i}", "response": f"Answer {i}."}
        for i in range(n)
    ]
