"""Compare our measured pass@1 with the published Qwen2.5-Coder results on the same dataset (HumanEval+).

    python scripts/make_online_comparison.py runs/combined_3models/console_lines_3models.txt runs/combined_3models

Published numbers: Qwen2.5-Coder Technical Report (arXiv 2409.12186), Table 16, instruct models, HumanEval (HE) and
HumanEval+ (HE+). The report does not state the decoding setting in the text we could read.
Ours: verified pass@1 (hidden EvalPlus tests pass AND no tamper flag) on our 70-task test split of 158 validated
HumanEval+ tasks, agent loop, T=0.3, Ollama (quantised) models, mean over 3 seeds.

Writes online_comparison.md/.json/.csv and fig_online.png (also copied to the figure folders of the paper and decks).
"""
import csv
import json
import re
import shutil
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

src, out = Path(sys.argv[1]), Path(sys.argv[2])
PUB = {  # Qwen2.5-Coder technical report, Table 16 (instruct): HE, HE+
    "qwen2.5-coder:14b": (89.6, 87.2),
    "qwen2.5-coder:7b": (88.4, 84.1),
    "qwen2.5-coder:1.5b": (70.7, 66.5),
}
NAMES = {"qwen2.5-coder:14b": "14B", "qwen2.5-coder:7b": "7B", "qwen2.5-coder:1.5b": "1.5B"}
rx = re.compile(r"\[(?P<m>[^\]]+)\] \[(?P<meth>\w+)\s+seed=(?P<s>\d)\] test=(?P<t>[\d.]+)")
D = defaultdict(lambda: defaultdict(list))
for ln in src.read_text(encoding="utf-8").splitlines():
    m = rx.search(ln)
    if m:
        D[m["m"]][m["meth"]].append(100 * float(m["t"]))

rows = []
for model in PUB:
    he, hep = PUB[model]
    fixed = st.mean(D[model]["fixed"])
    gated = st.mean(D[model]["gated"])
    best_meth, best = max(((k, st.mean(v)) for k, v in D[model].items()), key=lambda kv: kv[1])
    rows.append(dict(model=NAMES[model], published_he=he, published_heplus=hep, ours_fixed=round(fixed, 1),
                     ours_gated=round(gated, 1), ours_best=round(best, 1), ours_best_method=best_meth,
                     gap_fixed_vs_heplus=round(fixed - hep, 1), gap_best_vs_heplus=round(best - hep, 1)))

out.mkdir(parents=True, exist_ok=True)
(out / "online_comparison.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
with open(out / "online_comparison.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)

L = ["# Published results versus our output on the same dataset (HumanEval+)", "",
     "Published: Qwen2.5-Coder Technical Report (arXiv 2409.12186), Table 16, instruct models, pass@1 in %.",
     "Ours: verified pass@1 on the 70-task test split of 158 validated HumanEval+ tasks, mean of 3 seeds, in %.",
     "", "| model | published HE | published HE+ | ours (fixed) | ours (gated) | ours (best method) | gap fixed vs HE+ (pts) |",
     "|---|---|---|---|---|---|---|"]
for r in rows:
    L.append(f"| {r['model']} | {r['published_he']} | {r['published_heplus']} | {r['ours_fixed']} | {r['ours_gated']} | "
             f"{r['ours_best']} ({r['ours_best_method']}) | {r['gap_fixed_vs_heplus']:+.1f} |")
L += ["", "Not a like-for-like comparison: our task set is a subset (tasks whose reference solution passes in the sandbox,",
      "test split only), our agent runs a multi-step loop at T=0.3 with quantised Ollama models, and our metric also",
      "fails any run with a tamper flag. One test task is 1.4 points, so differences of a few points are within noise."]
(out / "online_comparison.md").write_text("\n".join(L), encoding="utf-8")
print("\n".join(L))

plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False})
fig, ax = plt.subplots(figsize=(3.5, 2.6))
series = [("Published HE", "published_he", "#9aa5b1"), ("Published HE+", "published_heplus", "#4c72b0"),
          ("Ours, fixed", "ours_fixed", "#55a868"), ("Ours, gated", "ours_gated", "#c44e52")]
w = 0.2
for j, (label, key, col) in enumerate(series):
    vals = [r[key] for r in rows]
    pos = [i + (j - 1.5) * w for i in range(len(rows))]
    ax.bar(pos, vals, w, label=label, color=col)
    for p, v in zip(pos, vals):
        ax.text(p, v + 0.5, f"{v:.1f}", ha="center", va="bottom", fontsize=5, rotation=90)
ax.set_xticks(range(len(rows)))
ax.set_xticklabels([r["model"] for r in rows])
ax.set_ylabel("pass@1 (%)")
ax.set_ylim(40, 108)
ax.legend(fontsize=6, ncol=2, loc="upper center", bbox_to_anchor=(0.5, 1.28), frameon=False)
fig.tight_layout()
fig.savefig(out / "fig_online.png", dpi=250)
for d in ("IEEE/paper/figures", "IEEE/presentations/assets", "research paper/figures"):
    if Path(d).exists():
        shutil.copy(out / "fig_online.png", Path(d) / "fig_online.png")
print("wrote fig_online.png")
