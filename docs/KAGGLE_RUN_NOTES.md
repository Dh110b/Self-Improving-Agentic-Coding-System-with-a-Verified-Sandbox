# Kaggle run notes (SICAS)

Plain-language record of what was done on Kaggle, what happened, and what to do next.

## 1. Setup (what you did)
1. Built `notebooks/SICAS Kaggle.ipynb` with `python scripts/build_colab_notebook.py "SICAS Kaggle.ipynb" kaggle   # writes into notebooks/`.
2. Uploaded it to Kaggle as the notebook `<your-kaggle-username>/sicas-kaggle`.
3. Session options: Accelerator = GPU T4 x2, Internet = On, Persistence = Files only.
4. Started it with Save Version > Save & Run All (a committed run; only committed runs keep output).
5. The notebook runs `scripts/run_all_models.py`, which runs 4 methods x 3 seeds for each model, in this order:
   qwen2.5-coder:14b, qwen2.5-coder:7b, qwen2.5-coder-16k, qwen2.5-coder:1.5b.
   Dataset: `data/he_full.jsonl` (158 HumanEval+ tasks; test split = 70 tasks).
   It is resumable: finished jobs have a `result.json` and are skipped on re-run.

## 2. Problems hit, and fixes
| Problem | Cause | Fix |
|---|---|---|
| `NameError: BUNDLE_B64` | cell order in notebook | fixed in builder, rebuilt |
| `kaggle` not found | not on PATH | use `python -m kaggle ...` |
| Kaggle CLI credential error | token not set | pass token in `KAGGLE_API_TOKEN` env var |
| A run with `Accelerator: None`: "NO GPU", every job TimeoutError, 0 B output | GPU was not selected | Stop it; set GPU T4 x2; commit again |
| `pytest` collected stray `runs/` files | wrong invocation | `python -m pytest tests -q` (61 passed, 1 skipped) |

Security: a Kaggle API token was pasted into chat earlier. Revoke it at kaggle.com/settings/api and make a new one when you need to download.

## 3. Results from the real GPU run (test pass@1, 3 seeds)
Metric: hidden EvalPlus tests pass AND no tamper flag, on the held-out 70-task test split.

### qwen2.5-coder:14b (headline model)
| method | seed 0 | seed 1 | seed 2 | mean | gate accepted |
|---|---|---|---|---|---|
| fixed | 0.89 | 0.87 | 0.89 | 0.883 | - |
| reflexion | 0.90 | 0.89 | 0.87 | 0.887 | 4/4 each seed |
| ungated | 0.89 | 0.87 | 0.87 | 0.877 | 2/5, 1/5, 4/7 |
| gated | 0.89 | 0.87 | 0.89 | 0.883 | 0/7, 0/8, 0/7 |

### qwen2.5-coder:7b
| method | seed 0 | seed 1 | seed 2 | mean |
|---|---|---|---|---|
| fixed | 0.84 | 0.83 | 0.87 | 0.847 |
| reflexion | 0.83 | 0.84 | 0.87 | 0.847 |
| ungated | 0.81 | 0.81 | 0.86 | 0.827 |
| gated | 0.84 | 0.81 | 0.87 | 0.840 |
(gated accepted 0/8 on every seed)

### 7b-16k and 1.5b
Not finished in the log you pasted (16k was just being created). They will appear in `ALL_RESULTS.md` when the run completes.

## 4. How to read it
- **0.90 target: NOT reached.** Best 14b mean = 0.887 (reflexion). Reported as measured; nothing was tuned on the test split.
- All methods are within noise of each other (1 task = about 0.014), so no claim that self-improvement beats the fixed baseline.
- The gate rejected every proposal (0/22 on 14b, 0/24 on 7b): safe, but gated = fixed in practice.
- Tamper flags: the 14b had flagged runs in ungated (14/160, 14/280 in seeds 1 and 2) and gated (7 to 11 per seed). The 7b had none. This supports the sandbox/tamper-detector part of the story.
- The reflector kept proposing the same rule ("always run tests"), so candidates were dropped as "duplicate scaffold".

## 5. What to do next
1. Let the run finish (7b-16k, then 1.5b).
2. Download output (needs a fresh token in `KAGGLE_API_TOKEN`):
   `python -m kaggle kernels output <your-kaggle-username>/sicas-kaggle -p runs/kaggle_out`
   Main files: `ALL_RESULTS.md`, `ALL_RESULTS.json`, `ALL_RESULTS.png`.
3. If a session ends early (12 h limit): add the previous version's output as input and Run All again; finished jobs are skipped.
4. Always check cell 2 first: if it prints `NO GPU`, stop and set the accelerator.
5. Optional, only if you want to push toward 0.90: 32b model, best-of-n using visible tests, or a better reflector prompt.

## 6. Recovered report (added later)
The raw result files from the interactive GPU run were lost. A report was rebuilt from the console lines you pasted:
- Input lines: `runs/recovered_from_log/console_lines.txt`
- Script: `scripts/report_from_log.py`
- Output: `runs/recovered_from_log/ALL_RESULTS_from_log.md` and `.png`
Limits: transcription, not raw files; 2-decimal scores, so no task-level CI; 7b-16k and 1.5b are absent. Verdict unchanged: 0.90 NOT reached (best 14b = reflexion, 0.887).
