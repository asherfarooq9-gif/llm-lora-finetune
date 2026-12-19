# Interview notes

Honest framing to open with: "I built and tested the pipeline end to end on a tiny random model on CPU; I ran / have not yet run it on a real model on Colab" (say whichever is true once you have done COLAB_RUN.md).

## 10 likely questions

1. **What is LoRA and why use it?** Instead of updating a weight matrix W, freeze it and learn a low-rank update `B @ A` (rank `r`, scaled by `alpha/r`). Only A and B train, so far fewer parameters, less optimiser memory, and the adapter is a small file. In `modeling.build_lora_config`, `r=8`, `alpha=16`, targets `all-linear`.
2. **What is QLoRA and where is it in your code?** Load the frozen base in 4-bit NF4 (with double quantisation), keep LoRA adapters in higher precision. In `modeling.load_base_model` behind `model.load_in_4bit`. I could not test it (needs CUDA + bitsandbytes), and I say so.
3. **What fraction of parameters trains?** On my tiny stand-in it measured 8,704 / 142,144 = 6.12 % (`r=4`). That is a property of a toy model; for a real model I must read `run_summary.json` from my Colab run.
4. **Why completion-only loss?** So the model learns to produce answers, not to imitate user prompts. TRL masks the prompt for prompt/completion data; `evaluate.perplexity` uses the same mask so the numbers are comparable.
5. **How do you prevent train/val leakage?** Dedup on a normalised prompt key (NFKC, case-fold, whitespace), split by hash of that same key, then `check_leakage` fails the run if any key is in both splits. Tests cover case/whitespace/unicode variants.
6. **How is the split deterministic?** `sha256(f"{seed}|{prompt_key}")` ordering, not file order or global RNG. Same seed + same data = same split, even if the file is reordered (tested).
7. **How do you evaluate, and what can't you conclude?** Val perplexity before/after (adapter disabled vs enabled) plus 6 fixed prompts with a format checker. With ~8 val rows and 6 prompts it is a smoke check; I would not claim the model "improved" from it alone.
8. **How do checkpoint/resume work?** `save_steps` writes `checkpoint-N` (model adapter, optimiser, scheduler, RNG state via the HF Trainer); `resume_from_checkpoint: auto` picks the newest. A test trains 2 steps, resumes to 4, and asserts the resume path and step count.
9. **Why is the revision required?** Reproducibility and supply-chain safety: a floating `main` can change weights or code under you. bandit B615 flags unpinned downloads. `trust_remote_code` is off by default for the same reason.
10. **What would you do with a bigger budget?** Larger real dataset with proper held-out set, several seeds and ranks, task-specific metric, compare against few-shot prompting of the base model (does fine-tuning even beat it?), and measure memory/time.

## 5 things you must understand before listing this on a CV

1. What a low-rank update is, and why only A/B train (be able to sketch `W + (alpha/r) B A`).
2. The difference between what this repo **tested** (wiring on a tiny random model) and what it has **not** shown (any real quality gain). Never say "improved accuracy" unless you ran Colab and recorded it.
3. Chat templates and loss masking: why prompt tokens are masked and what happens if the template is wrong.
4. Overfitting on 50 rows: the sample data is a toy; a falling train loss there is expected and not evidence of skill.
5. Why data hygiene (dedup, leakage check, pinned model revision, seeds) matters more than the training loop for trustworthy results - and which of those this repo implements.
