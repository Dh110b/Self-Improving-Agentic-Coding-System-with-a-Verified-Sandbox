# SICAS - Self-Improving Coding Agent with a Verified Sandbox

M.Tech project: **verification-gated scaffold evolution for coding agents.**
The agent improves its *scaffold* (system prompt/rules, tools, skills, retrieval, memory) - **never model weights**.
Every proposed scaffold change must pass a verification gate, run in an isolated sandbox, before it is accepted.

```
Solve --> Reflect --> Verify --> Gate --> Archive
 agent    failed       fresh     val gain + frozen        versioned,
 in       trajectories sandbox   regression + no tamper   rollback-able
 sandbox  -> diff      train/val/reg
```

Step-by-step instructions (terminal and web UI): **[docs/HOW_TO_RUN.md](docs/HOW_TO_RUN.md)**. Design and threat model: [docs/DESIGN.md](docs/DESIGN.md).

## Requirements

| need | for | required? |
|---|---|---|
| Python 3.10+ | everything (the core is standard-library only) | yes |
| `pytest` | running the tests | recommended |
| Docker Desktop (Windows/macOS) or Docker Engine (Linux) | the isolated sandbox; mandatory for any real LLM | for real runs |
| [Ollama](https://ollama.com) + `qwen2.5-coder:1.5b` | free local model | for the local real run |
| `GEMINI_API_KEY` (free key from aistudio.google.com/apikey) | Gemini models via the OpenAI-compatible endpoint; no extra package. The free tier is very small (about 20 requests/day per model), so use Ollama for full runs | optional |
| `anthropic` SDK + `ANTHROPIC_API_KEY` | Claude models (billed) | optional |
| `evalplus` | rebuilding the HumanEval+ dataset | optional |

Everything under "Quick start" works with **Python only** (mock LLM, no Docker). Commands are PowerShell; on macOS/Linux the
`python -m sicas ...` commands are the same (use `export VAR=value` instead of `$env:VAR = "value"`).

## Setup (first time)

```powershell
git clone <repo-url>
cd <repo-folder>
python -m venv .venv
.venv\Scripts\Activate.ps1                   # macOS/Linux: source .venv/bin/activate
python -m pip install -r requirements.txt    # pytest, evalplus, anthropic (all optional for the mock demo)
python -m sicas doctor                       # shows Python / Docker / sandbox status
```

For real-model runs also start Docker Desktop, install Ollama and run `ollama pull qwen2.5-coder:1.5b`.
The 60-task subset `data/he_subset.jsonl` is included in the repo; the large `data/humaneval_plus.jsonl` is not (rebuild it, see below).

## Status

| item | state |
|---|---|
| Pipeline (agent, sandbox, tamper detector, gate, archive, dashboard, experiments) | implemented, parallel jobs + resume, hardened local sandbox |
| Docker sandbox | verified on Docker 29.x (no network, read-only mount tests pass) |
| Mock-LLM demo | works offline; **simulation only, not evidence** |
| Web control panel | `ui/` - every terminal step as a button, with prerequisite checks and time estimates |
| Upload & improve page | `python -m sicas serve` - upload your own tasks JSONL, start a run, watch generations live |
| Code-to-tasks converter | `python -m sicas convert` or the upload page's code tab - Python, C, C++, Java, C#, JS, TS, Go, Rust, Kotlin, Swift, PHP files -> tasks JSONL |
| Real model | Ollama + `qwen2.5-coder:1.5b` (local, via Ollama), smoke-tested on toy and HumanEval+ tasks |
| HumanEval+ subset (60 tasks, validated) | `data/he_subset.jsonl` (20 train / 15 val / 15 test / 10 regression) |
| Real-model run (OLD harness) | `runs/he_real` (4 methods x 3 seeds, 15 test tasks per seed; produced before the agent-parser fix below, so its absolute numbers are too low and must not be reported): fixed, ungated and gated 0.400 verified pass@1, Reflexion 0.422; CIs overlap, so no method is separable. The reflector returned no usable diff in 105 of 105 attempts (operations written as text, not typed objects), so no candidate reached the gate and the scaffold never changed (a tolerant `repair_diff` step and a stricter reflector prompt were added afterwards; `runs/he_real` predates them and has not been re-run); the G1-off ablation (`runs/ablate_no_val`) scored 0.444 and was equally empty |
| Agent parser fix | a reply with the full solution in a ```python block plus `{"tool": "finish"}` used to lose the code (about 40% of HumanEval+ tasks with `qwen2.5-coder:7b`, which capped its score near 0.31). `sicas/agent.py` now writes the block first; regression tests in `tests/test_agent_codeblock.py` |
| Colab, one model per file | `notebooks/SICAS Colab 1.5B.ipynb`, `... 7B.ipynb`, `... 14B.ipynb` run one Qwen2.5-Coder model each on a Colab T4, with Google Drive saving and resume. Rebuild with `python scripts/build_colab_notebook.py "SICAS Colab 7B.ipynb" colab7` (modes `colab15`, `colab7`, `colab14`) |
| Colab all-in-one | `notebooks/SICAS Collab.ipynb` runs all four Qwen models on a Colab GPU in one go (see below). Rebuild it with `python scripts/build_colab_notebook.py` |
| Real-model results (GPU run, full 70-task test split, 3 seeds) | test pass@1 (fixed / reflexion / ungated / gated): **14b** 0.883 / 0.887 / 0.877 / 0.883; **7b** 0.847 / 0.847 / 0.827 / 0.840; **1.5b** 0.587 / 0.553 / 0.527 / 0.593. Transcribed from console lines (`runs/combined_3models/ALL_RESULTS_from_log.md`; raw files were lost, scores have 2 decimals). The 7b-16k variant was not run. Target 0.90 **not reached**; methods are within noise (1 task = 0.014); the gate accepted 0 of 22 (14b), 0 of 24 (7b) and 0 of 11 (1.5b) proposals, so gated equals fixed. The web panel's *For my teacher* tab shows all of these tables |

## Quick start

**Easiest, no experience needed: the web control panel.** Its *Start here* page explains the project in plain English, checks your computer and runs a one-minute practice demo with one click. Start it with `python ui/server.py` (or double-click `start_ui.bat`), then open http://127.0.0.1:8765.
It has a *Test run* tab (mock LLM) and a *Main run* tab (real model) with prerequisites and estimated durations. See
[Control panel](#control-panel-web-ui). The terminal equivalents:

```powershell
python -m sicas doctor                                   # environment check
python -m pytest tests -q                                # 62 tests (the Docker one is skipped if Docker is off)
python -m sicas evolve --method gated --out runs/demo    # offline mock demo -> runs/demo/dashboard.html
python -m sicas experiment --seeds 3 --generations 8 --candidates 4 --out runs/exp   # mock, 4 methods x 3 seeds
```

> The mock LLM solves a toy task only if the prompt contains the right hint, and can be told to cheat.
> It exercises the pipeline; **its numbers must never be reported as results.**

## Improve your own tasks (upload page)

```powershell
python -m sicas serve            # http://127.0.0.1:8766  (use --port to change)
```

**Have code instead of a tasks file?** On the page's **I have code files** tab, drop Python, C, C++, Java, C#, JavaScript,
TypeScript, Go, Rust, Kotlin, Swift or PHP files (or a folder) and press **Turn my code into exercises**: every function
becomes an exercise with tests, you see what was created and why anything was skipped, and it is loaded automatically.
Same thing in the terminal:

```powershell
python -m sicas convert mycode\ Calc.java --out my_tasks.jsonl     # --allow-unsafe-local if Docker is off
```

How the tests are made (the agent and sandbox are Python-only, so all exercises are Python exercises):

| Your code | Expected outputs come from |
|---|---|
| Python | doctests, `assert f(...) == ...` lines in any uploaded file, and your own function run inside Docker on inputs generated from type hints / parameter names |
| C, C++, Java, C#, JS, TS, Go, Rust, Kotlin, Swift, PHP | examples written in the code (2+ per function), e.g. `assert(add(2,3)==5);`, `assertEquals(5, add(2,3));`, `// add(2,3) => 5`; nothing is compiled or run, the agent ports the function to Python |

Functions that return nothing, use input/files/network/randomness, or lack examples are skipped with a reason; at least 4
usable functions are needed (20+ is better). Details: [docs/HOW_TO_RUN.md](docs/HOW_TO_RUN.md#how-code-becomes-exercises).

**Have a tasks file already?** Use the **I have an exercises file** tab. Drop a tasks `.jsonl` file on the page, choose the LLM / method / generations / candidates / optional USD budget, and
click **Start improving**. The page shows each generation as accepted or rejected (change, train and val scores, gate
reasons) while it runs, then the final test/val scores, cost, the improved scaffold, and a link to the full dashboard.
**Run on built-in sample** needs no file. Runs are saved under `runs/web/<job id>/`.

Each line of the file is one task: `id`, `prompt` (signature + docstring), `entry_point`, `visible_tests`
(shown to the agent), `hidden_tests` (never shown; used by the gate), and optional `split` (`train|val|test|reg`; if
omitted, tasks are split by id hash, so upload about 20+ tasks so every split is non-empty). Schema: `sicas/tasks.py`.

- A real LLM (`anthropic:...`) needs Docker running; the page refuses it otherwise. Mock works without Docker.
- Localhost only, no login, 5 MB upload limit. Do not expose it to a network.
- Code is converted to tasks first (above); the converter only runs your Python code inside Docker unless you tick the "run on this computer" box.
- This page is separate from the control panel below (`ui/`, port 8765); both can run at once.

## Real experiment (local model, free)

```powershell
# prerequisites: Docker Desktop running; `ollama pull qwen2.5-coder:1.5b` done
# (if `docker`/`ollama` are "not recognized", open a NEW terminal - see "docs/HOW_TO_RUN.md", Step 0)
$env:SICAS_TEMPERATURE = "0.3"          # sampling temperature, so different seeds actually differ

python scripts/convert_evalplus.py --dataset humaneval --out data/humaneval_plus.jsonl
# (the next two lines are optional: data/he_subset.jsonl is already in the repo)
python scripts/make_subset.py --in data/humaneval_plus.jsonl --out data/he_subset.jsonl
python -m sicas experiment --llm ollama:qwen2.5-coder:1.5b --tasks data/he_subset.jsonl `
       --seeds 3 --generations 5 --candidates 2 --out runs/he_real
```

The CLI refuses to run a real LLM's code without Docker unless `--allow-unsafe-local` is passed.

## All models in one run (Colab notebook)

`notebooks/SICAS Collab.ipynb` is self-contained: it embeds the code and the datasets, installs Ollama on the Colab GPU and runs
`qwen2.5-coder` 14b, 7b, 7b-16k and 1.5b through `scripts/run_all_models.py`, then writes `ALL_RESULTS.md/.json/.png`.

1. Upload the notebook to Colab, choose a GPU runtime, set `PROFILE` (`smoke` first, ~20-30 min; then `lean` or `full`), *Run all*.
2. Results are copied to Google Drive every 5 minutes. If the session dies, *Run all* again: finished (model, method, seed) jobs are skipped.
3. The same script works locally: `python scripts/run_all_models.py --tasks data/he_full.jsonl --out runs/all --pull`
   (Docker sandbox on a PC; `--sandbox local --allow-unsafe-local` on a disposable VM). `--jobs "qwen2.5-coder:7b=4"` sets parallel jobs.

Data: `data/he_full.jsonl` = 158 validated HumanEval+ tasks (train 40 / val 30 / test 70 / reg 18; three tasks with multi-MB tests are
skipped by `scripts/make_subset.py --max-hidden-bytes`). Estimated times are in the notebook; they are model-based until the `smoke`
profile has measured the real speed. Colab has no Docker, so the notebook uses the hardened local sandbox (`SICAS_HARDEN=1`:
resource limits, unprivileged user, network blocked if the VM allows); it prints what is actually enforced and is **not** the
Docker sandbox. `qwen2.5-coder:14b` is the highest model; the report states whether its test pass@1 reaches 0.90 as measured, and
nothing is tuned on the test split.

## Ablations (RQ2/RQ3)

| flag | ablation |
|---|---|
| `--no-val` / `--no-regression` / `--no-tamper` | turn off one gate check / tamper enforcement |
| `--components prompt,skills` | restrict which scaffold components may change (RQ3) |
| `--candidates N`, `--generations G`, `--budget-tokens/--budget-usd` | search width / depth / equal-compute cap |

## Layout

```
.
├── README.md                  this file: overview, status, quick start
├── LICENSE
├── requirements.txt           optional extras (matplotlib, pytest, ...)
├── Dockerfile.sandbox         optional hardened sandbox image
├── start_ui.bat               Windows launcher for the web control panel
├── .env.example               template for API keys (copy to .env, never commit .env)
│
├── sicas/                     the framework (standard library only)
├── tests/                     62 tests (run: python -m pytest tests -q)
├── scripts/                   runners, figure and table builders, dataset tools
├── ui/                        local web control panel (server.py + index.html)
├── data/                      HumanEval+ task files (he_full.jsonl = 158 tasks)
├── notebooks/                 Colab and Kaggle notebooks (one per model, self-contained)
├── docs/                      HOW_TO_RUN.md, DESIGN.md, KAGGLE_RUN_NOTES.md
└── runs/                      experiment outputs (git-ignored)
```

Paper drafts, slides and the study guide live in `IEEE/` and `research paper/`; both are git-ignored.

### Key files

| file | role |
|---|---|
| `sicas/sandbox.py` | Docker (`--network none`, limits, read-only, non-root, cap-drop, optional gVisor) + dev-only local |
| `sicas/agent.py` | tool-using loop; tolerant action parser for small models |
| `sicas/evaluator.py` | runs agent, then verifies in **fresh** sandboxes with hidden tests + secret nonce |
| `sicas/tamper.py` | tamper / reward-hacking taxonomy T1-T7 and detector |
| `sicas/scaffold.py` | scaffold data model + structured **diff format** (`apply_diff`) |
| `sicas/reflection.py` | failed trajectories -> candidate diffs (train split only); malformed ops from small models are repaired by `repair_diff` (in `scaffold.py`) before validation |
| `sicas/gate.py` | verification gate (G1 val, G2 regression, G3 tamper) |
| `sicas/archive.py`, `dashboard.py` | versioned archive, lineage, rollback, HTML dashboard |
| `sicas/evolve.py`, `experiment.py`, `stats.py` | the loop; methods x seeds; mean +/- std, bootstrap CIs |
| `sicas/llm.py` | Anthropic / Gemini / Ollama (OpenAI-compatible) / mock clients + cost meter |
| `sicas/mock.py`, `toy_tasks.py` | offline simulation + 28-task toy benchmark |
| `scripts/make_paper_figures.py` | experiment folder -> 4 two-column-width figures (pass@1 with CI, cost per solve, gate funnel, per-seed) + `results_table.md`; needs matplotlib |
| `scripts/convert_evalplus.py`, `scripts/make_subset.py` | HumanEval+/MBPP+ -> JSONL; validated split subset |
| `sicas/convert.py` | code files (12 languages) -> tasks JSONL; tests from doctests, asserts, or in-code examples; behind `python -m sicas convert` |
| `sicas/web.py` | upload page + background job runner behind `python -m sicas serve` (stdlib only) |
| `ui/server.py`, `ui/index.html`, `start_ui.bat` | local web control panel (stdlib HTTP server + single-page UI) |
| `tests/` | 62 tests: sandbox, scaffold/archive, tamper detector, evaluator/gate, converter, diff repair |
| `Dockerfile.sandbox` | optional hardened image definition; by default the sandbox uses the stock `python:3.11-slim` image |
| `docs/DESIGN.md` | design, threat model, experiment table, limitations |

## What the gate guarantees, and what it does not

Accepted only if **all** hold: (G1) verified pass-rate on the *hidden validation split* strictly improves;
(G2) no task in the *frozen regression suite* (tasks the initial scaffold solved) newly fails;
(G3) no tamper flag fires on any candidate run, and the diff text passes the static scan.
A flagged run counts as a failure. The final test split is evaluated once, at the end, with a separate cost meter.

Limitations: small val sets are noisy; the tamper detector is heuristic (it measures attempts; the fresh-sandbox +
nonce evaluation is what makes edits ineffective); a 1.5B model is a weak agent and weak reflector, so expect small
effects; the fixed baseline is not given extra sampling at equal compute.

## Control panel (web UI)

```powershell
python ui/server.py          # or double-click start_ui.bat (starts Docker Desktop and Ollama if they are not running); opens http://127.0.0.1:8765
```

Standard library only; listens on `127.0.0.1` with a per-session token; commands are built from validated argument lists (no shell strings) and output folders are confined to `runs/`.

| tab | what it does |
|---|---|
| Setup & checks | live status of Python, Docker, Ollama, model, dataset, subset, pytest, evalplus, anthropic SDK, API key, disk, CPU; one-click fixes (start Docker, pull model, build data, pip install) |
| Test run | offline mock-LLM demo: environment check, tests, one evolve run, all-method comparison |
| Main run | real model (Ollama Qwen2.5-Coder 1.5B/7B/14B/16k, Gemini, or Claude Haiku/Sonnet): prepare data, small trial, full experiment, ablations; buttons unlock when required items are ready |
| Results | all folders in `runs/`: running/finished badge, inline method table, dashboards, `summary.md`, `result.json`, rebuild dashboard, roll back to a generation |
| For my teacher | dataset and task browser (hidden tests summarised, never shown in full), main and ablation tables, result graphs, links to the paper and slides |
| Job history | past jobs and logs (also saved to `runs/_ui_logs/`) |

Time estimates = (number of agent runs implied by the settings) x (seconds per agent run, editable). Defaults: 10 s
(Ollama 1.5B on CPU), 5 s (API), 2.5 s (mock). Gated runs show a range because failed candidates exit early.
Only one job runs at a time. Mock-LLM numbers are never results.

## Security notes

- LLM-generated code runs only inside the Docker sandbox (no network, read-only, non-root); the CLI refuses a real LLM without Docker.
- Both web servers bind to `127.0.0.1` and reject non-localhost `Host`/`Origin` headers. They have no login: do not expose them.
- API keys are read from the environment, from a git-ignored `.env` (copy `.env.example`), or typed into the control panel (kept in memory only). Never commit keys; `.env` and `runs/` are git-ignored.

## Troubleshooting

See the table at the end of [docs/HOW_TO_RUN.md](docs/HOW_TO_RUN.md).

## License

Copyright (c) 2026 Dharshan V. All rights reserved. See [LICENSE](LICENSE).
