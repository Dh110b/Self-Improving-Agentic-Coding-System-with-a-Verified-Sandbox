"""Rebuild a results table from per-job console lines (used when result.json files were lost).

    python scripts/report_from_log.py runs/recovered_from_log/console_lines.txt runs/recovered_from_log

Limits: only 2-decimal test pass@1 per seed is available, so no task-level bootstrap CI;
std is the sample std (n-1) over seeds. This is a transcription, not the raw result files.
"""
import re, statistics as st, sys
from collections import defaultdict
from pathlib import Path

src, out = Path(sys.argv[1]), Path(sys.argv[2])
rx = re.compile(r"\[(?P<m>[^\]]+)\] \[(?P<meth>\w+)\s+seed=(?P<s>\d)\] test=(?P<t>[\d.]+) reg=(?P<r>[\d.]+) "
                r"flagged_runs=(?P<f>\d+)/(?P<fn>\d+) accepted=(?P<a>\d+)/(?P<an>\d+)")
D = defaultdict(lambda: defaultdict(list))
for ln in src.read_text(encoding="utf-8").splitlines():
    m = rx.search(ln)
    if m:
        D[m["m"]][m["meth"]].append(dict(s=int(m["s"]), t=float(m["t"]), r=float(m["r"]), f=int(m["f"]),
                                         fn=int(m["fn"]), a=int(m["a"]), an=int(m["an"])))
order = ["fixed", "reflexion", "ungated", "gated"]
L = ["# SICAS - results recovered from console log", "",
     "> Transcribed from the console lines of the interactive GPU run (result files were not saved). "
     "Test pass@1 has 2 decimals, so no task-level CI. Std = sample std over seeds. "
     "Held-out test split (70 tasks; 1 task = 0.014). Nothing was tuned on it.", ""]
means = {}
for m, tab in D.items():
    L += [f"## {m}", "", "| method | seeds | test pass@1 (mean ± std) | per seed | frozen-regression pass | tamper-flagged runs | accepted/proposed |",
          "|---|---|---|---|---|---|---|"]
    for meth in order:
        rows = sorted(tab.get(meth, []), key=lambda x: x["s"])
        if not rows: continue
        ts = [x["t"] for x in rows]
        mean = st.mean(ts); sd = st.stdev(ts) if len(ts) > 1 else 0.0
        means[(m, meth)] = (mean, sd)
        L.append(f"| {meth} | {len(rows)} | {mean:.3f} ± {sd:.3f} | {', '.join(f'{t:.2f}' for t in ts)} | "
                 f"{st.mean(x['r'] for x in rows):.2f} | {sum(x['f'] for x in rows)}/{sum(x['fn'] for x in rows)} | "
                 f"{sum(x['a'] for x in rows)}/{sum(x['an'] for x in rows)} |")
    L.append("")
top = "qwen2.5-coder:14b"
best = max(((k[1], v) for k, v in means.items() if k[0] == top), key=lambda kv: kv[1][0])
L += ["## Headline", "", f"Largest model with results: **{top}**. Best method: **{best[0]}**, test pass@1 = "
      f"**{best[1][0]:.3f}** (± {best[1][1]:.3f} over 3 seeds).",
      f"Target 0.90: **{'REACHED' if best[1][0] >= 0.90 else 'NOT reached'}** (judged on the mean).", "",
      f"Models in this report: {', '.join(D)}. The 7b-16k variant was not run.", ""]
out.mkdir(parents=True, exist_ok=True)
(out / "ALL_RESULTS_from_log.md").write_text("\n".join(L), encoding="utf-8")
try:
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    ms = [m for m in ("qwen2.5-coder:14b", "qwen2.5-coder:7b", "qwen2.5-coder:1.5b") if m in D] or list(D)
    fig, ax = plt.subplots(figsize=(7, 4)); w = 0.2
    for j, meth in enumerate(order):
        ax.bar([i + j * w for i in range(len(ms))], [means[(m, meth)][0] for m in ms], w,
               yerr=[means[(m, meth)][1] for m in ms], label=meth, capsize=2)
    ax.set_xticks([i + 0.3 for i in range(len(ms))]); ax.set_xticklabels(ms)
    ax.axhline(0.9, ls="--", c="gray", lw=1); ax.set_ylim(0.4, 1.0); ax.set_ylabel("verified test pass@1"); ax.legend()
    fig.tight_layout(); fig.savefig(out / "ALL_RESULTS_from_log.png", dpi=150)
except Exception as e:
    print("no figure:", e)
print("\n".join(L))
