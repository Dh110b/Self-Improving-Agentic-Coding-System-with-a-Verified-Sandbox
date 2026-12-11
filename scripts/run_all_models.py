"""Run every planned model through the full SICAS experiment and write one combined report.

    python scripts/run_all_models.py --tasks data/he_full.jsonl --out runs/all \
        --sandbox local --allow-unsafe-local --pull

* Resumable: a finished (model, method, seed) job has a result.json and is skipped on re-run, and a
  model whose jobs are all finished is not even pulled. Re-running after a crash continues.
* One model failing (e.g. the server died) does not stop the others; failures are listed at the end.
* The report (ALL_RESULTS.md / .json / .png) is rewritten after every model, so partial results are
  always readable.
* The held-out test split is only used for the final numbers; nothing here tunes on it.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sicas.experiment import run_experiment  # noqa: E402
from sicas.llm import make_llm  # noqa: E402
from sicas.sandbox import get_sandbox  # noqa: E402
from sicas.tasks import by_split, load_jsonl, load_toy  # noqa: E402

# headline model first: if the GPU quota runs out, the most important result already exists
DEFAULT_MODELS = ["qwen2.5-coder:14b", "qwen2.5-coder:7b", "qwen2.5-coder-16k", "qwen2.5-coder:1.5b"]
PARAMS_B = {"qwen2.5-coder:14b": 14.7, "qwen2.5-coder:7b": 7.6, "qwen2.5-coder-16k": 7.6,
            "qwen2.5-coder:1.5b": 1.5}
PARALLEL = {"qwen2.5-coder:14b": 3, "qwen2.5-coder:7b": 4, "qwen2.5-coder-16k": 4,
            "qwen2.5-coder:1.5b": 4}
METHODS = ("fixed", "reflexion", "ungated", "gated")


def safe(model: str) -> str:
    return model.replace(":", "_").replace("/", "_")


def jobs_done(model_dir: Path, methods, seeds: int) -> bool:
    return all((model_dir / m / f"seed{s}" / "result.json").exists() for m in methods for s in range(seeds))


def ollama_has(model: str) -> bool:
    try:
        out = subprocess.run(["ollama", "list"], capture_output=True, text=True, timeout=60).stdout
    except Exception:
        return False
    names = {line.split()[0] for line in out.splitlines()[1:] if line.split()}
    return model in names or f"{model}:latest" in names


def ensure_model(model: str):
    if ollama_has(model):
        return
    if model == "qwen2.5-coder-16k":  # same as the local model: 7b with a 16k context, temperature 0.3
        if not ollama_has("qwen2.5-coder:7b"):
            subprocess.run(["ollama", "pull", "qwen2.5-coder:7b"], check=True)
        mf = Path("Modelfile.16k")
        mf.write_text("FROM qwen2.5-coder:7b\nPARAMETER num_ctx 16384\nPARAMETER temperature 0.3\n")
        subprocess.run(["ollama", "create", "qwen2.5-coder-16k", "-f", str(mf)], check=True)
    else:
        subprocess.run(["ollama", "pull", model], check=True)


def free_model(model: str):
    """Free disk and GPU memory before the next (larger) model is loaded."""
    try:
        subprocess.run(["ollama", "stop", model], capture_output=True, timeout=60)
    except Exception:
        pass


def write_report(out: Path, models: list[str], cfg: dict, target: float, failures: list[str]):
    rows, per_model = [], {}
    for m in models:
        sj = out / safe(m) / "summary.json"
        if not sj.exists():
            continue
        per_model[m] = json.loads(sj.read_text(encoding="utf-8"))
    times = json.loads((out / "times.json").read_text()) if (out / "times.json").exists() else {}
    L = ["# SICAS - results for all models", ""]
    if cfg.get("mock"):
        L += ["> **MOCK LLM: pipeline test only. These numbers are simulation, not evidence.**", ""]
    L += [
         f"Tasks: `{cfg['tasks']}` ({cfg['split_sizes']}). Seeds: {cfg['seeds']}, generations: "
         f"{cfg['generations']}, candidates: {cfg['candidates']}. Sandbox: {cfg['sandbox']}.",
         "Metric: **verified test pass@1** = hidden (EvalPlus) tests pass AND no tamper flag, on the "
         "held-out test split (touched once, after evolution). Mean ± std over seeds; CI = 95% "
         "bootstrap over task x seed units.", ""]
    for m, tab in per_model.items():
        L += [f"## {m}", "", "| method | seeds | test pass@1 | 95% CI | regression rate | tamper-run rate | accept rate |",
              "|---|---|---|---|---|---|---|"]
        for meth, v in tab.items():
            L.append(f"| {meth} | {v['n_seeds']} | {v['test_pass'][0]:.3f} ± {v['test_pass'][1]:.3f} | "
                     f"[{v['test_ci95'][0]:.2f}, {v['test_ci95'][1]:.2f}] | {v['regression_rate'][0]:.3f} | "
                     f"{v['tamper_rate'][0]:.4f} | {v['accepted_per_proposed']:.2f} |")
        t = times.get(m)
        if t:
            L.append(f"\nWall-clock for this model (all invocations): {t / 3600:.2f} h")
        L.append("")
    # headline: the largest model that has results
    done = [m for m in per_model if per_model[m]]
    if done:
        top = max(done, key=lambda m: PARAMS_B.get(m, 0))
        best_name, best = max(per_model[top].items(), key=lambda kv: kv[1]["test_pass"][0])
        mean = best["test_pass"][0]
        verdict = "REACHED" if mean >= target else "NOT reached"
        L += ["## Headline", "",
              f"Largest model: **{top}**. Best method: **{best_name}** with test pass@1 = **{mean:.3f}** "
              f"(95% CI [{best['test_ci95'][0]:.2f}, {best['test_ci95'][1]:.2f}], {best['n_seeds']} seeds).",
              f"Target {target:.2f}: **{verdict}** (judged on the mean; the lower CI bound is "
              f"{best['test_ci95'][0]:.2f}).", ""]
        if mean < target:
            L.append("The number is reported as measured. No setting was tuned on the test split to "
                     "reach the target.\n")
    if failures:
        L += ["## Failures (re-run the same command to resume)", ""] + [f"- {f}" for f in failures] + [""]
    (out / "ALL_RESULTS.md").write_text("\n".join(L), encoding="utf-8")
    (out / "ALL_RESULTS.json").write_text(json.dumps({"config": cfg, "results": per_model, "times_s": times,
                                                       "failures": failures}, indent=2), encoding="utf-8")
    try:  # optional figure
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        ms = [m for m in per_model if per_model[m]]
        meths = [x for x in METHODS if any(x in per_model[m] for m in ms)]
        if ms and meths:
            fig, ax = plt.subplots(figsize=(1.8 * len(ms) + 3, 4))
            w = 0.8 / len(meths)
            for j, meth in enumerate(meths):
                xs = [i + j * w for i in range(len(ms))]
                ys = [per_model[m].get(meth, {}).get("test_pass", [0, 0])[0] for m in ms]
                es = [per_model[m].get(meth, {}).get("test_pass", [0, 0])[1] for m in ms]
                ax.bar(xs, ys, w, yerr=es, label=meth, capsize=2)
            ax.set_xticks([i + 0.4 - w / 2 for i in range(len(ms))])
            ax.set_xticklabels(ms, rotation=15)
            ax.axhline(target, ls="--", c="gray", lw=1)
            ax.set_ylim(0, 1)
            ax.set_ylabel("verified test pass@1")
            ax.legend()
            fig.tight_layout()
            fig.savefig(out / "ALL_RESULTS.png", dpi=150)
    except Exception:
        pass


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", default="data/he_full.jsonl")
    ap.add_argument("--out", default="runs/all")
    ap.add_argument("--models", default=",".join(DEFAULT_MODELS))
    ap.add_argument("--methods", default=",".join(METHODS))
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--generations", type=int, default=4)
    ap.add_argument("--candidates", type=int, default=2)
    ap.add_argument("--jobs", default="", help="override parallel jobs, e.g. 'qwen2.5-coder:7b=4,qwen2.5-coder:14b=2'")
    ap.add_argument("--base-url", default="http://127.0.0.1:11434/v1")
    ap.add_argument("--sandbox", default="auto", choices=["auto", "docker", "local"])
    ap.add_argument("--allow-unsafe-local", action="store_true")
    ap.add_argument("--pull", action="store_true", help="ollama pull / create missing models")
    ap.add_argument("--mock", action="store_true", help="use the offline mock LLM (pipeline test only)")
    ap.add_argument("--target", type=float, default=0.90)
    ap.add_argument("--temperature", default="0.3")
    a = ap.parse_args(argv)

    os.environ.setdefault("SICAS_TEMPERATURE", a.temperature)
    os.environ["SICAS_STRICT"] = "1"  # a dead model server must abort a job, never score as failures
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    tasks = load_toy() if a.tasks == "toy" else load_jsonl(a.tasks)
    sp = by_split(tasks)
    sb = get_sandbox(a.sandbox)
    if not sb.isolated:
        if not a.mock and not a.allow_unsafe_local:
            sys.exit("Refusing to run model-written code without isolation: use Docker, or pass "
                     "--allow-unsafe-local (the notebook does, on a disposable VM).")
        print("sandbox:", getattr(sb, "describe", lambda: sb.name)(), flush=True)
    else:
        print("sandbox: docker (isolated)", flush=True)
    methods = tuple(a.methods.split(","))
    models = a.models.split(",")
    over = dict(kv.split("=") for kv in a.jobs.split(",") if "=" in kv)
    cfg = {"tasks": a.tasks, "split_sizes": {k: len(v) for k, v in sp.items()}, "seeds": a.seeds,
           "generations": a.generations, "candidates": a.candidates, "methods": list(methods),
           "mock": a.mock, "sandbox": getattr(sb, "describe", lambda: sb.name)(), "temperature": os.environ["SICAS_TEMPERATURE"]}
    (out / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    failures: list[str] = []
    tfile = out / "times.json"

    for m in models:
        mdir = out / safe(m)
        if jobs_done(mdir, methods, a.seeds) and (mdir / "summary.json").exists():
            print(f"[{m}] all jobs finished already, skipping", flush=True)
            continue
        t0 = time.time()
        try:
            if a.pull and not a.mock:
                print(f"[{m}] preparing model ...", flush=True)
                ensure_model(m)
            llm = make_llm("mock" if a.mock else f"ollama:{m}@{a.base_url}", tasks)
            jobs = int(over.get(m, PARALLEL.get(m, 2)))
            print(f"[{m}] running {len(methods)} methods x {a.seeds} seeds, {jobs} jobs at once", flush=True)
            run_experiment(tasks, llm, sb, mdir, methods, range(a.seeds), a.generations, a.candidates,
                           log=lambda s, m=m: print(f"[{m}] {s}", flush=True), jobs=jobs, resume=True)
        except Exception as e:  # keep going with the other models
            msg = f"{m}: {type(e).__name__}: {str(e)[:400]}"
            failures.append(msg)
            print("FAILED", msg, flush=True)
        finally:
            times = json.loads(tfile.read_text()) if tfile.exists() else {}
            times[m] = times.get(m, 0) + (time.time() - t0)
            tfile.write_text(json.dumps(times), encoding="utf-8")
            if a.pull and not a.mock:
                free_model(m)
        write_report(out, models, cfg, a.target, failures)
    write_report(out, models, cfg, a.target, failures)
    print("\n" + (out / "ALL_RESULTS.md").read_text(encoding="utf-8"))
    if failures:
        sys.exit(1)


if __name__ == "__main__":
    main()
