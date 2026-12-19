"""Command-line interface: prepare | train | evaluate | merge | infer | smoke."""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path

from .config import Config, load_config
from .errors import LoraFtError


def _add_config_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--config", required=True, help="path to YAML config")
    p.add_argument(
        "--set", dest="overrides", action="append", default=[], metavar="KEY=VALUE",
        help="override a config value, e.g. --set train.learning_rate=1e-4 (repeatable)",
    )  # fmt: skip


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="lora-ft", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for name, help_ in [
        ("prepare", "validate/dedup/split the dataset"),
        ("train", "prepare data and fine-tune with LoRA/QLoRA"),
        ("evaluate", "perplexity + before/after generations"),
        ("merge", "merge the adapter into the base model and export"),
        ("infer", "generate a reply with the fine-tuned adapter"),
    ]:
        p = sub.add_parser(name, help=help_)
        _add_config_args(p)
        if name in {"evaluate", "merge", "infer"}:
            p.add_argument("--adapter", help="adapter dir (default: <output_dir>/adapter)")
        if name == "merge":
            p.add_argument("--out", required=True, help="NEW or empty output directory")
        if name == "infer":
            p.add_argument("--prompt", required=True)
    smoke = sub.add_parser("smoke", help="offline end-to-end run on a tiny random-init model (CPU)")
    smoke.add_argument("--data-dir", default="data", help="dir with sample + eval prompt files")
    return parser


def _adapter_dir(cfg: Config, given: str | None) -> str:
    return given or str(Path(cfg.train.output_dir) / "adapter")


def _run(args: argparse.Namespace) -> int:
    if args.command == "smoke":
        from .smoke import run_smoke

        with tempfile.TemporaryDirectory(prefix="lora_ft_smoke_") as tmp:
            print(json.dumps(run_smoke(Path(tmp), args.data_dir), indent=2))
        return 0
    cfg = load_config(args.config, args.overrides)
    if args.command == "prepare":
        from .train import prepare_and_save

        _, _, report = prepare_and_save(cfg)
        print(json.dumps(report.__dict__, indent=2))
    elif args.command == "train":
        from .train import run_training

        print(json.dumps(run_training(cfg), indent=2))
    elif args.command == "evaluate":
        from .data import load_examples
        from .evaluate import evaluate, write_report
        from .modeling import load_for_inference

        model, tok = load_for_inference(cfg, _adapter_dir(cfg, args.adapter))
        val = load_examples(Path(cfg.data.processed_dir) / "val.jsonl")
        print(f"report written to {write_report(cfg, evaluate(cfg, model, tok, val))}")
    elif args.command == "merge":
        from .merge import check_output_dir, merge_and_save
        from .modeling import load_for_inference

        check_output_dir(args.out)  # fail before the slow model load
        model, tok = load_for_inference(cfg, _adapter_dir(cfg, args.adapter), quantized=False)
        print(f"merged model saved to {merge_and_save(model, tok, args.out)}")
    elif args.command == "infer":
        from .infer import generate_text
        from .modeling import load_for_inference

        model, tok = load_for_inference(cfg, _adapter_dir(cfg, args.adapter))
        print(
            generate_text(
                model, tok, args.prompt, cfg.data.system_prompt, cfg.eval.max_new_tokens,
                cfg.data.max_instruction_chars,
            )
        )  # fmt: skip
    return 0


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return _run(args)
    except LoraFtError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
