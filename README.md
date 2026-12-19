# llm-lora-finetune

A small, reproducible **LoRA / QLoRA fine-tuning pipeline** for a small open causal language model, built on `transformers` + `peft` + `trl`. Data prep with validation and leakage checks, chat-template prompting, training with checkpoint/resume, before/after evaluation, adapter merge/export, inference, and a Colab notebook that runs the same code.

> **Toy/demo data.** `data/sample_formalize.jsonl` is 50 original rows ("rewrite an informal sentence formally") written for this repo. It exists to exercise the pipeline, not to produce a useful model.

## Status (read this first)

| | |
|---|---|
| **Run here (CPU sandbox, Python 3.12)** | Full test suite (54 tests, 97% line coverage of `src/lora_ft`), `ruff`, `mypy --strict`, `bandit`, `pip-audit`. An end-to-end pipeline on a **tiny randomly-initialised Llama-architecture model** (142,144 parameters, locally trained tokenizer): data prep -> LoRA training (3-4 steps) -> checkpoint -> resume -> adapter save/reload -> perplexity + before/after generation -> merge -> inference, all via the real CLI code paths. |
| **Torch-free tests only** | Python 3.11 and 3.13 (data + config tests, 28 pass, the 4 torch-dependent test files skipped). The full torch/TRL stack was installed and tested on 3.12 only; the CI matrix covers 3.11-3.13 but **has not run yet** (nothing is pushed). |
| **NOT run here** | Any real pretrained model (huggingface.co is unreachable from the build sandbox), any GPU, bf16/fp16, **QLoRA / 4-bit (`bitsandbytes`) - written, untested**, the Colab notebook, Docker (no Dockerfile: this is a Colab/laptop project). |
| **You must run** | `notebooks/train_colab.ipynb` following `docs/COLAB_RUN.md`, then record the loss curve, before/after outputs and perplexities **yourself**. There are no results in this repo because none were produced. |

## What the tiny stand-in proves (and does not)

The smoke test builds a random-init model from a config (hidden 64, 2 layers, vocab 282-400) and trains LoRA (`r=4`, all linear layers) for a few steps.

* Measured here: trainable parameters = **8,704 of 142,144 = 6.12 %** (tiny stand-in; with real models and `r=8` the fraction is typically far smaller because the frozen base is orders of magnitude bigger - do not quote 6.12 % as a property of any real model).
* Loss is finite; the adapter saves, reloads onto a fresh base and changes the logits; merging reproduces the adapter's logits; resuming continues from `checkpoint-N`.
* It proves the **code paths work**. The loss values (~6.0) and generated text are meaningless, and no quality claim follows from them.

## Architecture

```mermaid
flowchart LR
  A[JSONL instruction/response] --> B[validate schema]
  B --> C[dedup by normalised prompt]
  C --> D[length filter]
  D --> E[deterministic hash split]
  E --> F{leakage check}
  F -->|prompt in both splits| X[fail closed]
  F --> G[chat template + token-length filter]
  G --> H[TRL SFTTrainer + PEFT LoRA<br/>completion-only loss]
  H --> I[checkpoints / log_history.json]
  H --> J[adapter]
  J --> K[evaluate: val perplexity + before/after + format check]
  J --> L[merge to standalone model]
  J --> M[infer]
```

## Quickstart

```bash
uv venv --python 3.12 .venv && source .venv/bin/activate
uv pip install -e ".[dev]"            # or: uv pip install -r requirements.lock.txt && uv pip install -e . --no-deps

pytest                                 # CPU, offline, ~10 s
lora-ft smoke                          # whole pipeline on a tiny random model (offline)
lora-ft prepare --config configs/example.yaml --set model.name_or_path=x --set model.revision=abc123  # data step only
```

Real training needs a model **you choose** (see below):

```bash
cp configs/example.yaml configs/mine.yaml      # fill model.name_or_path and model.revision
lora-ft train    --config configs/mine.yaml
lora-ft evaluate --config configs/mine.yaml
lora-ft infer    --config configs/mine.yaml --prompt "Rewrite the sentence in a formal register: gotta run"
lora-ft merge    --config configs/mine.yaml --out outputs/merged   # must be a new/empty dir
```

Any config value can be overridden: `--set train.learning_rate=1e-4 --set lora.r=16`. Unknown keys are rejected.

### Choosing a model

`model.name_or_path` and `model.revision` are **required with no default**. This repo never guesses weights, and the author could not verify any model id from the build sandbox. Candidates to look at (verify each yourself on its Hugging Face page, check its licence, and copy a commit SHA into `revision`): small instruct/chat models in the ~0.5B-1.5B parameter range from the Qwen, SmolLM, Llama or Gemma families. The model needs a **chat template** (the code fails closed without one). Floating refs (`main`, `master`, `HEAD`) are rejected so a run is reproducible and so `bandit` does not flag unpinned downloads.

## Configuration

| Section.key | Default | Meaning |
|---|---|---|
| `model.name_or_path` / `model.revision` | **required** | Base model repo id and pinned commit SHA/tag |
| `model.load_in_4bit` | false | QLoRA (NF4 + double quant); CUDA + `bitsandbytes`, untested |
| `model.trust_remote_code` | false | Leave off unless you audited the model code |
| `data.path`, `val_fraction`, `max_seq_length`, `max_file_mb` | sample, 0.1, 512, 20 | Input file and limits |
| `data.min_chars`, `max_instruction_chars`, `max_response_chars` | 2, 2000, 4000 | Length filter |
| `lora.r`, `alpha`, `dropout`, `target_modules` | 8, 16, 0.05, `all-linear` | LoRA hyper-parameters |
| `train.seed`, `epochs`, `max_steps`, `batch_size`, `grad_accum`, `learning_rate` | 42, 3, -1, 4, 1, 2e-4 | Optimisation |
| `train.eval_steps`, `save_steps`, `save_total_limit` | 20, 20, 2 | Eval/checkpoint cadence |
| `train.resume_from_checkpoint` | null | `auto` = newest checkpoint in `output_dir`, or an explicit path |
| `eval.prompts_path`, `max_new_tokens`, `report_path` | `data/eval_prompts.jsonl`, 64, `eval_report.json` | Fixed eval prompt set (6 prompts with format rules) |

## Data format

One JSON object per line with exactly `instruction` and `response` (non-empty strings, no control characters). Extra keys are rejected. Prompts are deduplicated after NFKC + case-fold + whitespace normalisation (first occurrence wins), rows outside the length limits are dropped, then a deterministic split ranks rows by `sha256(seed|normalised prompt)` so the split does not depend on file order. A leakage check then fails the run if any normalised prompt is in both splits. Examples longer than `data.max_seq_length` **tokens** are dropped (not silently truncated).

## Evaluation (what the script measures)

* **Validation perplexity** = exp(mean NLL over completion tokens), computed for the base model (adapter disabled) and the tuned model on the same `val.jsonl`.
* **Side-by-side greedy generations** on `data/eval_prompts.jsonl`, with a simple exact-format checker (single line, ends with punctuation, forbidden slang substrings, max words). The report stores raw pass counts, not scores. These 6 prompts are a smoke check, not a benchmark.

## Test / lint commands

```bash
pytest --cov                 # 54 passed, 97% coverage (measured here)
ruff check . && ruff format --check .
mypy                         # strict, src only
bandit -q -r src
pip-audit                    # "No known vulnerabilities found" when run here
```

## Limitations

* No real-model result exists in this repo; see Status.
* 50 toy rows: any model fine-tuned on them will overfit; the sample proves wiring only.
* Perplexity on 7-8 validation rows is extremely noisy; the format checker is a crude proxy.
* Pins (`torch 2.16`, `transformers 5.27`, `trl 1.20`, `peft 0.22`) are very recent; the Colab runtime's preinstalled `torch` may need upgrading (see `docs/COLAB_RUN.md`). `requirements.lock.txt` is a Linux/x86-64/CPython-3.12 freeze that includes CUDA wheels.
* Single GPU/CPU only (no multi-GPU or DeepSpeed); no sequence packing; the loss-masking logic assumes the template renders the prompt as a strict prefix of the full conversation (it fails closed otherwise).
* Review: the `code-review` skill (high effort) found 9 issues, all fixed (see git log); a manual security read found no secrets, no `eval`/`exec`/`subprocess`, YAML via `safe_load` only, `trust_remote_code` off by default. Resuming loads optimiser state with `torch.load` (pickle-based): only resume from checkpoints you created.
* Training/eval data is not scanned for PII or licence issues: that is on you.

## What I would do next

Run the Colab notebook and record real numbers; add a held-out set larger than 8 rows; add an LLM-free task metric specific to a real use case; try several `r` values with identical seeds; add a model-card template for the exported adapter.

See also: `docs/DECISIONS.md`, `docs/INTERVIEW_NOTES.md`, `docs/COLAB_RUN.md`. MIT licensed.
