"""Build `SICAS Collab.ipynb`: ONE self-contained notebook that runs every planned model on a Colab GPU.

    python scripts/build_colab_notebook.py            # writes "notebooks/SICAS Collab.ipynb"

The notebook embeds the code (sicas/, scripts/, a few tests) and the datasets as a base64 zip, so
the notebook is the only file to upload. Rebuild it after changing any code.
"""
from __future__ import annotations

import base64
import io
import json
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# ---- run-count / time model (estimates; the notebook replaces them by measurements as it runs) --
SPLITS = {"smoke": dict(train=20, val=15, test=15, reg=10), "full": dict(train=40, val=30, test=70, reg=18)}
PROFILES = {
    # name: (tasks file, models, seeds, generations, candidates, methods)
    "smoke": ("data/he_subset.jsonl", ["qwen2.5-coder:1.5b", "qwen2.5-coder:7b"], 1, 1, 1, ["fixed", "gated"]),
    "lean": ("data/he_full.jsonl", ["qwen2.5-coder:14b", "qwen2.5-coder:7b", "qwen2.5-coder-16k",
                                    "qwen2.5-coder:1.5b"], 2, 3, 2, ["fixed", "reflexion", "ungated", "gated"]),
    "full": ("data/he_full.jsonl", ["qwen2.5-coder:14b", "qwen2.5-coder:7b", "qwen2.5-coder-16k",
                                    "qwen2.5-coder:1.5b"], 3, 4, 2, ["fixed", "reflexion", "ungated", "gated"]),
    # one model per notebook (modes kaggle14 / kaggle7 / kaggle15), same settings as the main runs (3 seeds, 4 generations)
    "one14": ("data/he_full.jsonl", ["qwen2.5-coder:14b"], 3, 4, 2, ["fixed", "reflexion", "ungated", "gated"]),
    "one7": ("data/he_full.jsonl", ["qwen2.5-coder:7b"], 3, 4, 2, ["fixed", "reflexion", "ungated", "gated"]),
    "one15": ("data/he_full.jsonl", ["qwen2.5-coder:1.5b"], 3, 4, 2, ["fixed", "reflexion", "ungated", "gated"]),
}
# assumed effective seconds per agent run with parallel jobs on a T4 (single-stream decode measured at
# ~35 tok/s for the 7b; the parallel speed-up and the other models are ASSUMPTIONS)
SEC_PER_RUN = {"qwen2.5-coder:14b": 9.0, "qwen2.5-coder:7b": 4.5, "qwen2.5-coder-16k": 5.0,
               "qwen2.5-coder:1.5b": 1.2}


def runs_per_seed(method: str, sp: dict, gens: int, cands: int) -> float:
    tr, va, te, rg = sp["train"], sp["val"], sp["test"], sp["reg"]
    frozen = 0.85 * rg
    base = rg + tr + (te + va + frozen)                      # v0 regression + train + final test/val/reg
    if method == "fixed":
        return base
    if method == "reflexion":
        return base + gens * tr
    if method == "ungated":
        return base + gens * cands * tr
    # gated: baseline also scores val + reg; each candidate scores val, and (if it passes ~half the
    # time) reg + train as well
    return base + va + frozen + gens * cands * (va + 0.5 * (frozen + tr))


def estimate(profile: str) -> tuple[dict, float]:
    tasks, models, seeds, gens, cands, methods = PROFILES[profile]
    sp = SPLITS["smoke" if profile == "smoke" else "full"]
    runs = seeds * sum(runs_per_seed(m, sp, gens, cands) for m in methods)
    hours = {m: runs * SEC_PER_RUN[m] / 3600 for m in models}
    return {"runs_per_model": round(runs)}, sum(hours.values()), hours


def time_table() -> str:
    lines = ["| profile | what it runs | agent runs per model | est. hours per model (14b / 7b / 7b-16k / 1.5b) | **est. total** |",
             "|---|---|---|---|---|"]
    desc = {"smoke": "60 tasks, 1.5b + 7b, fixed + gated, 1 seed, 1 generation (checks that everything works)",
            "lean": "158 tasks, all 4 models, 4 methods, 2 seeds, 3 generations, 2 candidates",
            "full": "158 tasks, all 4 models, 4 methods, 3 seeds, 4 generations, 2 candidates",
            "one14": "158 tasks, 14b ONLY, 4 methods, 3 seeds, 4 generations, 2 candidates (the Kaggle 14B notebook)",
            "one7": "158 tasks, 7b ONLY, 4 methods, 3 seeds, 4 generations, 2 candidates (the Kaggle 7B notebook)",
            "one15": "158 tasks, 1.5b ONLY, 4 methods, 3 seeds, 4 generations, 2 candidates (the Kaggle 1.5B notebook)"}
    for p in PROFILES:
        info, total, hours = estimate(p)
        h = " / ".join(f"{hours[m]:.1f}" if m in hours else "-" for m in
                       ["qwen2.5-coder:14b", "qwen2.5-coder:7b", "qwen2.5-coder-16k", "qwen2.5-coder:1.5b"])
        lines.append(f"| `{p}` | {desc[p]} | ~{info['runs_per_model']} | {h} | **~{total:.1f} h** |")
    return "\n".join(lines)


# ---- bundle ----------------------------------------------------------------------------------
BUNDLE_FILES = (["data/he_full.jsonl", "data/he_subset.jsonl"]
                + [f"scripts/{n}" for n in ("run_all_models.py", "make_subset.py", "convert_evalplus.py")]
                + [f"tests/{n}" for n in ("test_agent_codeblock.py", "test_reflection_prompt.py",
                                          "test_local_hardened.py", "test_scaffold_archive.py",
                                          "test_tamper.py", "test_repair.py")]
                + [str(p.relative_to(ROOT)).replace("\\", "/") for p in sorted((ROOT / "sicas").rglob("*.py"))])


def make_bundle() -> str:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        for rel in BUNDLE_FILES:
            z.write(ROOT / rel, rel)
    return base64.b64encode(buf.getvalue()).decode()


cells: list[dict] = []


def md(s: str):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": s.strip("\n").splitlines(True)})


_K = False


def code(s: str, hidden: bool = False):
    if _K:
        s = s.replace("/content/", "/kaggle/working/")
        s = s.replace("tasks, models, seeds, gens, cands, methods = PROFILES[PROFILE]",
                      "tasks, models, seeds, gens, cands, methods = PROFILES[PROFILE]\n"
                      "if ONLY_MODELS.strip():\n    models = [m.strip() for m in ONLY_MODELS.split(',')]")
    meta = {"cellView": "form"} if hidden else {}
    cells.append({"cell_type": "code", "metadata": meta, "execution_count": None, "outputs": [],
                  "source": s.strip("\n").splitlines(True)})


def build(platform: str = "colab") -> dict:
    global _K
    K = platform == "kaggle"
    _K = K
    BASE = "/kaggle/working" if K else "/content"
    cells.clear()
    if K:
        md("""
# SICAS on Kaggle (free GPU): run every model in one go

**Set up once:** (1) phone-verify your Kaggle account (needed for GPU and internet). (2) *File > Import notebook* and upload this file.
(3) Right panel *Session options*: **Accelerator = GPU T4 x2** (or P100), **Internet = On**, **Persistence = Files only**.
(4) *Run All*. Free quota is about 30 GPU-hours a week and one session lasts at most about 12 hours.

**To continue after a session ends** (the full run needs several): click **Save Version > Save & Run All (Commit)** *before* the session
dies, or just let a commit run. Next time open the notebook, *Add Input > Your Work/Notebook Output > this notebook's previous version*,
and Run All again. Cell 2 finds the earlier results under `/kaggle/input`, restores them and skips every finished job.
Models run largest first (14b), so the headline result exists first. Set `ONLY_MODELS` to `qwen2.5-coder:14b` in the next cell to run
just that one before anything else.

The estimated times below are model-based for a T4, not measurements. Kaggle's T4 x2 is a similar speed for this workload.
""")
    md(f"""
# SICAS Collab: run every model in one go

**One file, one run.** This notebook contains the code and the datasets. It installs Ollama on the Colab GPU, then runs
**Qwen2.5-Coder 14b, 7b, 7b-16k and 1.5b** through the full experiment (fixed / reflexion / ungated / gated, several seeds)
and prints one results table, a figure and a downloadable zip.

**How to use**
1. *Runtime > Change runtime type > T4 GPU* (or better). 2. `PROFILE` is already set to `full` (the only profile you need).
3. *Runtime > Run all*. 4. Keep the tab open. If the session dies, upload/open the notebook again and **Run all**: finished jobs are
loaded from Google Drive and skipped, so nothing is lost.

## Estimated run time (T4 GPU)
These are **model-based estimates, not measurements** (assumed seconds per agent run with parallel jobs: 14b 9 s, 7b 4.5 s, 7b-16k 5 s, 1.5b 1.2 s).
The `smoke` profile measures the real speed on your session and cell 7 then prints a corrected projection.

{time_table()}

A free Colab session gives a few hours of GPU at a time, so `lean` / `full` take several sessions (each resumes where the last stopped).
Colab Pro (L4/A100) is roughly 2x faster. Models run largest first, so the headline (14b) result exists early.

## What changed compared with the earlier runs (important)
* **Parser bug fixed.** Earlier runs scored about 0.31 with the 7b because a reply with the full solution in a ```python block plus
  `{{"tool": "finish"}}` lost the code (about 40% of tasks). This notebook uses the fixed agent.
* **Bigger test set.** 158 validated HumanEval+ tasks: train 40 / val 30 / **test 70** / regression 18 (was 15 test tasks).
* **Honest target.** The headline reports the measured test pass@1 of the largest model and whether it reaches 0.90. Nothing is tuned on the test split.
* **Sandbox.** Colab has no Docker. Model-written code runs in a *hardened local sandbox* (resource limits, unprivileged user, network blocked when the VM allows it;
  cell 5 prints exactly what is enforced). It is **not** the Docker sandbox: say so in the paper, or re-run the final numbers locally with Docker.
""")
    if K:
        cells.pop()  # the Colab-specific intro; replace by the shared facts below
        md(f"""
## Estimated run time (T4)
{time_table()}

Parser bug fixed (earlier ~0.31 scores were invalid); 158 validated HumanEval+ tasks (test split 70); nothing is tuned on the test split;
the headline reports the measured pass@1 of the largest model and whether it reaches the 0.90 target.
Model-written code runs in a hardened local sandbox (no Docker on Kaggle): say so in the paper, or re-run final numbers locally with Docker.
""")

    if K:
        code(r'''
#@title 1. Settings { display-mode: "form" }
PROFILE = "full"
TARGET = 0.90
ONLY_MODELS = ""     # e.g. "qwen2.5-coder:14b" to run just that model first; empty = all four
BASE = "/kaggle/working"
''')
        code(r'''
#@title 2. GPU / internet check and restore earlier results
import os, subprocess, shutil, glob, urllib.request
_gpu = subprocess.run("nvidia-smi --query-gpu=name,memory.total --format=csv,noheader", shell=True,
                      capture_output=True, text=True).stdout.strip()
print(_gpu or "NO GPU")
if not _gpu:   # a CPU-only session wastes the whole run (an earlier one ran 11 hours and produced nothing)
    raise SystemExit("NO GPU: stop this session, set Session options > Accelerator > GPU T4 x2, then Save Version > Save & Run All.")
try:
    urllib.request.urlopen("https://ollama.com", timeout=10)
except Exception as e:
    raise SystemExit("No internet: Session options > Internet > On (needs a phone-verified account). " + str(e))
DRIVE_OUT = None
OUT = f"{BASE}/sicas_out/{PROFILE}"
os.makedirs(OUT, exist_ok=True)
# earlier session? "Add Input > notebook output" puts it under /kaggle/input/**; find result folders there
found = sorted({os.path.dirname(f) for f in glob.glob("/kaggle/input/**/config.json", recursive=True)
                if os.path.exists(os.path.join(os.path.dirname(f), "times.json"))
                or glob.glob(os.path.join(os.path.dirname(f), "*", "*", "seed*", "result.json"))})
for d in found:
    shutil.copytree(d, OUT, dirs_exist_ok=True)
    print("restored earlier results from", d)
if not found:
    print("no earlier results found: starting fresh")
''')
    else:
        code(r'''
#@title 1. Settings { display-mode: "form" }
PROFILE = "full"      #@param ["full"]
TARGET = 0.90          #@param {type:"number"}
USE_DRIVE = True       #@param {type:"boolean"}
''')

        code(r'''
#@title 2. GPU check and Google Drive (keeps results if the session dies)
import os, subprocess, shutil
print(subprocess.run("nvidia-smi --query-gpu=name,memory.total --format=csv,noheader", shell=True,
                     capture_output=True, text=True).stdout.strip() or "NO GPU: Runtime > Change runtime type > T4 GPU")
DRIVE_OUT = None
if USE_DRIVE:
    try:
        from google.colab import drive
        drive.mount("/content/drive")
        DRIVE_OUT = f"/content/drive/MyDrive/SICAS_results/{PROFILE}"
        os.makedirs(DRIVE_OUT, exist_ok=True)
    except Exception as e:   # popup blocked / wrong account: carry on without Drive (results are still zipped in cell 8)
        DRIVE_OUT = None
        print("WARNING: Google Drive not mounted (" + str(e)[:120] + ").\n"
              "Continuing WITHOUT Drive: if the session dies, results since the start are lost. "
              "To fix: allow popups, use one signed-in Google account, then Runtime > Restart session and Run all.")
OUT = f"/content/sicas_out/{PROFILE}"
os.makedirs(OUT, exist_ok=True)
if DRIVE_OUT and os.listdir(DRIVE_OUT):   # restore finished jobs from an earlier session
    shutil.copytree(DRIVE_OUT, OUT, dirs_exist_ok=True)
    print("restored earlier results from Drive:", sorted(os.listdir(OUT)))
''')

    code("BUNDLE_B64 = '''" + "@@BUNDLE@@" + "'''")  # placeholder, filled in below

    code(r'''
#@title 3. Unpack the project (code + datasets are inside this notebook)
import base64, io, sys, zipfile
PROJECT = "/content/sicas_project"
shutil.rmtree(PROJECT, ignore_errors=True)
zipfile.ZipFile(io.BytesIO(base64.b64decode(BUNDLE_B64))).extractall(PROJECT)
sys.path.insert(0, PROJECT)
print(sorted(os.listdir(PROJECT)), sorted(os.listdir(PROJECT + "/data")))
''')


    code(r'''
#@title 4. Self-test (about 15 s): the fixed agent, sandbox and gate work on this VM
r = subprocess.run([sys.executable, "-m", "pytest", "-q", "-x", "tests", "-p", "no:cacheprovider"], cwd=PROJECT,
                   capture_output=True, text=True)
print(r.stdout[-1500:], r.stderr[-500:])
assert r.returncode == 0, "self-test failed: send this output to the developer"
from sicas.sandbox import LocalSandbox
SB = LocalSandbox(harden=True)
print("SANDBOX:", SB.describe())
''')

    code(r'''
#@title 5. Install and start Ollama on the GPU
import time, urllib.request
subprocess.run("apt-get -qq install -y zstd > /dev/null 2>&1", shell=True)
r = subprocess.run("curl -fsSL https://ollama.com/install.sh | sh", shell=True, capture_output=True, text=True)
if r.returncode != 0:
    raise SystemExit("Ollama install failed (is the internet/DNS up? try Runtime > Disconnect and delete runtime):\n" + r.stderr[-1500:])
env = dict(os.environ, OLLAMA_HOST="127.0.0.1:11434", OLLAMA_NUM_PARALLEL="4", OLLAMA_CONTEXT_LENGTH="4096",
           OLLAMA_KEEP_ALIVE="24h", OLLAMA_MAX_LOADED_MODELS="1")
subprocess.run("pkill -f 'ollama serve'", shell=True)
server = subprocess.Popen(["ollama", "serve"], env=env, stdout=open("/content/ollama.log", "w"), stderr=subprocess.STDOUT)
for _ in range(60):
    try:
        urllib.request.urlopen("http://127.0.0.1:11434/api/tags", timeout=2); break
    except Exception:
        time.sleep(1)
else:
    raise SystemExit("Ollama did not start; see /content/ollama.log")
print("ollama is up")
''')

    code(r'''
#@title 6. RUN EVERYTHING (this is the long cell; keep the tab open)
import json, threading, time as _t
PROFILES = @@PROFILES@@
tasks, models, seeds, gens, cands, methods = PROFILES[PROFILE]

def sync_to_drive():   # copy results (not scratch workspaces) to Drive every 5 minutes
    while not STOP.is_set():
        if DRIVE_OUT:
            try:
                shutil.copytree(OUT, DRIVE_OUT, dirs_exist_ok=True, ignore=shutil.ignore_patterns("_work", "_work_post"))
            except Exception as e:
                print("drive sync warning:", e)
        STOP.wait(300)
STOP = threading.Event()
syncer = threading.Thread(target=sync_to_drive, daemon=True); syncer.start()

cmd = [sys.executable, "-u", "scripts/run_all_models.py", "--tasks", tasks, "--out", OUT, "--models", ",".join(models),
       "--seeds", str(seeds), "--generations", str(gens), "--candidates", str(cands), "--methods", ",".join(methods),
       "--sandbox", "local", "--allow-unsafe-local", "--pull", "--target", str(TARGET)]
penv = dict(os.environ, SICAS_HARDEN="1", SICAS_TEMPERATURE="0.3")
t0 = _t.time()
proc = subprocess.Popen(cmd, cwd=PROJECT, env=penv, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
for line in proc.stdout:
    print(line, end="")
proc.wait()
STOP.set()
if DRIVE_OUT:
    shutil.copytree(OUT, DRIVE_OUT, dirs_exist_ok=True, ignore=shutil.ignore_patterns("_work", "_work_post"))
print(f"\nfinished in {(_t.time()-t0)/3600:.2f} h this session, exit code {proc.returncode}",
      "(non-zero: some jobs failed or the session ended; Run all again to resume)" if proc.returncode else "")
''')

    code(r'''
#@title 7. Results, measured speed and a corrected time projection
from IPython.display import Markdown, Image, display
import glob
rep = f"{OUT}/ALL_RESULTS.md"
if os.path.exists(rep):
    display(Markdown(open(rep, encoding="utf-8").read()))
if os.path.exists(f"{OUT}/ALL_RESULTS.png"):
    display(Image(f"{OUT}/ALL_RESULTS.png"))
# measured seconds per agent run, per model, and what the other profiles would then cost
times = json.load(open(f"{OUT}/times.json")) if os.path.exists(f"{OUT}/times.json") else {}
def n_runs(m):
    n = 0
    for f in glob.glob(f"{OUT}/{m.replace(':', '_')}/*/seed*/result.json"):
        r = json.load(open(f)); n += r["evolution"]["runs"] + sum(len(v) for v in r["final_runs"].values())
    return n
print("measured speed this far (effective seconds per agent run, parallel jobs included):")
for m in times:
    n = n_runs(m)
    if n: print(f"  {m:22s} {times[m]/n:6.2f} s/run  ({n} runs, {times[m]/3600:.2f} h)")
''')

    code(r'''
#@title 8. Download everything (zip of results; scratch files excluded)
shutil.make_archive("/content/SICAS_results", "zip", OUT)
try:
    from google.colab import files
    files.download("/content/SICAS_results.zip")
except Exception as e:
    print("zip is at /content/SICAS_results.zip", e)
''')

    nb = {"cells": cells, "metadata": {"accelerator": "GPU", "colab": {"gpuType": "T4", "provenance": []},
                                       **({"kaggle": {"accelerator": "nvidiaTeslaT4", "isInternetEnabled": True,
                                                      "isGpuEnabled": True}} if K else {}),
                                       "kernelspec": {"display_name": "Python 3", "name": "python3"},
                                       "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 0}
    s = json.dumps(nb, indent=1, ensure_ascii=False)
    return s


# one Kaggle notebook per model: mode -> (profile, ollama tag, label, file name)
SINGLE = {"kaggle14": ("one14", "qwen2.5-coder:14b", "14B", "SICAS Kaggle 14B.ipynb"),
          "kaggle7": ("one7", "qwen2.5-coder:7b", "7B", "SICAS Kaggle 7B.ipynb"),
          "kaggle15": ("one15", "qwen2.5-coder:1.5b", "1.5B", "SICAS Kaggle 1.5B.ipynb")}


# one Colab notebook per model: mode -> (profile, label, file name)
COLAB_SINGLE = {"colab15": ("one15", "1.5B", "SICAS Colab 1.5B.ipynb"),
                "colab7": ("one7", "7B", "SICAS Colab 7B.ipynb"),
                "colab14": ("one14", "14B", "SICAS Colab 14B.ipynb")}


def main():
    mode = sys.argv[2] if len(sys.argv) > 2 else "colab"
    kaggle = mode == "kaggle" or mode in SINGLE
    s = build("kaggle" if kaggle else "colab")
    if mode in SINGLE:                    # Kaggle notebook that runs only ONE Qwen2.5-Coder model
        prof, tag, label, _ = SINGLE[mode]
        _, total, _ = estimate(prof)
        long_note = (" The estimate is close to or above Kaggle's 12-hour session limit, so **commit before the session ends and run "
                     "again with the previous output added as input**: finished jobs are skipped." if total > 9 else "")
        s = s.replace('# SICAS on Kaggle (free GPU): run every model in one go',
                      f'# SICAS on Kaggle (free GPU): Qwen2.5-Coder {label} only')
        s = s.replace('PROFILE = \\"full\\"', f'PROFILE = \\"{prof}\\"')
        s = s.replace('ONLY_MODELS = \\"\\"     # e.g. \\"qwen2.5-coder:14b\\" to run just that model first; empty = all four',
                      f'ONLY_MODELS = \\"{tag}\\"   # this notebook runs the {label} model only')
        s = s.replace('Models run largest first (14b), so the headline result exists first. Set `ONLY_MODELS` to `qwen2.5-coder:14b` in the next cell to run\\njust that one before anything else.',
                      f'This copy runs **only the {label} model** (profile `{prof}`: 158 tasks, 4 methods, 3 seeds, 4 generations, 2 candidates; the same settings as the other models). '
                      f'Model-based estimate on a T4: about {total:.1f} h.{long_note}\\n'
                      '**Use Save Version > Save & Run All (Commit)** with Accelerator = GPU T4 x2: only a committed run keeps `/kaggle/working`, and cell 2 stops at once if there is no GPU.')
        assert prof in s and f"{label} model only" in s, f"{mode} placeholders not replaced"
    # fill the placeholders after json encoding so the (huge) base64 text is not re-escaped line by line
    bundle = make_bundle()
    nb = json.loads(s)
    for c in nb["cells"]:
        src = "".join(c["source"])
        if "@@BUNDLE@@" in src:
            c["source"] = [f"BUNDLE_B64 = '''{bundle}'''"]
        if "@@PROFILES@@" in src:
            c["source"] = src.replace("@@PROFILES@@", repr({k: tuple(v) for k, v in PROFILES.items()})).splitlines(True)
    if mode in COLAB_SINGLE:              # Colab notebook for ONE model (Drive saving, resumable)
        prof, label, _ = COLAB_SINGLE[mode]
        _, total, _ = estimate(prof)
        long_note = ("\n\n**This run is long.** The estimate is more than one Colab session (a free session often ends after a few hours "
                     "and can be cut off when idle). That is expected: keep Google Drive on, and each time the session ends open the notebook "
                     "again and *Run all*. Finished jobs are restored from Drive and skipped, so you only lose the job that was running. "
                     "Colab Pro or a Kaggle session gives longer sessions." if total > 5 else "")
        for c in nb["cells"]:
            src = "".join(c["source"])
            if src.startswith("# SICAS Collab"):
                c["source"] = (
                    f"# SICAS on Google Colab: Qwen2.5-Coder {label} only\n\n"
                    "**One file, one run.** Code and datasets are inside this notebook. It installs Ollama on the Colab GPU and runs the "
                    f"**{label}** model through the full experiment (158 tasks; fixed / reflexion / ungated / gated; 3 seeds, 4 generations, "
                    f"2 candidates). Model-based estimate on a T4: about {total:.1f} h (not a measurement; cell 7 prints the measured speed).\n\n"
                    "**How to use**\n"
                    "1. *Runtime > Change runtime type > T4 GPU*. 2. Optional first test: set `PROFILE` to `smoke` (about 20 min, pulls the 1.5B and 7B models); "
                    f"then switch back to `{prof}`. 3. *Runtime > Run all*, allow the Google Drive prompt, keep the tab open. "
                    "4. If the session dies, open the notebook again and **Run all**: finished jobs are restored from Drive and skipped."
                    + long_note + "\n\n"
                    "Model-written code runs in a hardened local sandbox (Colab has no Docker); say so in the paper.\n").splitlines(True)
                break
        for c in nb["cells"]:
            src = "".join(c["source"])
            if src.startswith("#@title 1. Settings"):
                c["source"] = src.replace('PROFILE = "full"      #@param ["full"]',
                                          f'PROFILE = "{prof}"     #@param ["{prof}", "smoke"]').splitlines(True)
                assert prof in "".join(c["source"])
    name = sys.argv[1] if len(sys.argv) > 1 else (SINGLE[mode][3] if mode in SINGLE else COLAB_SINGLE[mode][2] if mode in COLAB_SINGLE else "SICAS Collab.ipynb")
    (ROOT / "notebooks").mkdir(exist_ok=True)
    out = ROOT / "notebooks" / name
    out.write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"wrote {out} ({out.stat().st_size / 1e6:.1f} MB); bundle {len(bundle) / 1e6:.1f} MB base64")
    print(time_table())


if __name__ == "__main__":
    main()
