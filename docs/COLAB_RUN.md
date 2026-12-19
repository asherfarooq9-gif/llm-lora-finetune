# Running this on Colab (exact steps) and what to record

Nothing in this repo has been run on a GPU or against a real pretrained model. Your job is to do that once and record **real** results. Do not edit numbers into the README unless you saw them in your own run.

## Steps

1. Push this repo to your GitHub (`llm-lora-finetune`). Open `notebooks/train_colab.ipynb` in Colab (File -> Open notebook -> GitHub) and set Runtime -> Change runtime type -> **T4 GPU** (free tier is enough for a ~0.5B-1.5B model with LoRA).
2. Pick a model on huggingface.co: a **small instruct/chat** causal LM (has a chat template, licence you accept). Copy the exact repo id and, from "Files and versions" -> latest commit, a **commit SHA**. Paste them into `MODEL_ID` / `REVISION` (cell 5). `main` is rejected on purpose.
3. If gated (Llama/Gemma-style licences): accept the licence on the model page and `huggingface-cli login` / set `HF_TOKEN` in Colab Secrets. Never paste the token in the notebook or commit it.
4. Run cells top to bottom. Cell 4 (`lora-ft smoke`) should print a JSON summary with a finite `train_loss` in seconds; if it fails, stop and fix the environment first.
5. If pip complains about `torch` (the pins need `torch>=2.16`), run `!pip install -q "torch>=2.16"` and restart the runtime once. This is the most likely snag and has not been tested.
6. Cell 6 trains. If Colab disconnects, reconnect, re-run cells 1-3 and 5, then 6: `resume_from_checkpoint: auto` continues from the newest `outputs/colab/checkpoint-*` (copy it from Drive first if the VM was reset).
7. Run cells 7-9 (loss curve, evaluation, optional merge/infer). Optional QLoRA: set `USE_4BIT = True` after `pip install bitsandbytes` (untested; if it fails, record the error rather than hiding it).

## Expected outputs (qualitative only)

* Training prints loss every 5 steps and an eval loss every 10; the training loss should generally trend down. If it stays flat, NaNs, or the eval loss explodes, that is a finding worth recording (check learning rate / precision).
* `outputs/colab/` contains `adapter/`, `checkpoint-*/`, `log_history.json`, `run_summary.json`, `eval_report.json`, `loss_curve.png`.
* The evaluation prints val perplexity before/after, the count of format checks passed before/after, and each prompt's before/after text. With only 50 toy rows the "after" will likely mimic the training style; it may also be worse in other ways. Report what you see.

## Checklist - record these yourself (then add them to the README)

- [ ] Model id, **revision SHA**, licence, and GPU type
- [ ] Exact config used (`configs/colab.yaml`) and the git commit of this repo
- [ ] `run_summary.json`: trainable parameter count and **percentage for the real model**, global steps, final train loss, library versions
- [ ] Loss curve image (`loss_curve.png`): train and eval loss vs step
- [ ] `eval_report.json`: val perplexity before and after, format-check pass counts before and after
- [ ] The before/after generations for all 6 prompts, copied verbatim (including bad ones)
- [ ] Wall-clock training time and peak GPU memory (`nvidia-smi`), if you want to quote them
- [ ] Anything that failed or needed a workaround (torch version, QLoRA, auth)
- [ ] Your caveats: 50 toy rows, 6 eval prompts, one seed, one run
