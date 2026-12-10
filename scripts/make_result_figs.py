"""Draw the result graphs for the paper from the per-job console lines of all three models.

    python scripts/make_result_figs.py runs/combined_3models/console_lines_3models.txt IEEE/paper/figures

Writes fig_seed.png (per-seed pass@1), fig_reg.png (frozen-regression pass) and fig_cost.png (evolution cost).
"""
import re
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

src, out = Path(sys.argv[1]), Path(sys.argv[2])
rx = re.compile(r"\[(?P<m>[^\]]+)\] \[(?P<meth>\w+)\s+seed=(?P<s>\d)\] test=(?P<t>[\d.]+) reg=(?P<r>[\d.]+) "
                r"flagged_runs=(?P<f>\d+)/(?P<fn>\d+) accepted=(?P<a>\d+)/(?P<an>\d+) cost=\$(?P<c>[\d.]+)")
D = defaultdict(lambda: defaultdict(list))
for ln in src.read_text(encoding="utf-8").splitlines():
    m = rx.search(ln)
    if m:
        D[m["m"]][m["meth"]].append(dict(s=int(m["s"]), t=float(m["t"]), r=float(m["r"]), c=float(m["c"]),
                                        f=int(m["f"]), fn=int(m["fn"]), a=int(m["a"]), an=int(m["an"])))

MODELS = [("qwen2.5-coder:14b", "14B"), ("qwen2.5-coder:7b", "7B"), ("qwen2.5-coder:1.5b", "1.5B")]
METHODS = [("fixed", "Fixed", "#4c72b0"), ("reflexion", "Reflexion", "#dd8452"),
           ("ungated", "Ungated", "#55a868"), ("gated", "Gated", "#c44e52")]
plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False})


def grouped(key, ylabel, fname, ylim=None, fmt="{:.2f}"):
    fig, ax = plt.subplots(figsize=(3.5, 2.5))
    w = 0.2
    for j, (meth, label, col) in enumerate(METHODS):
        vals = [st.mean(x[key] for x in D[m][meth]) for m, _ in MODELS]
        pos = [i + (j - 1.5) * w for i in range(len(MODELS))]
        ax.bar(pos, vals, w, label=label, color=col)
        for p, v in zip(pos, vals):
            ax.text(p, v, fmt.format(v), ha="center", va="bottom", fontsize=5.5, rotation=90)
    ax.set_xticks(range(len(MODELS)))
    ax.set_xticklabels([n for _, n in MODELS])
    ax.set_ylabel(ylabel)
    if ylim:
        ax.set_ylim(*ylim)
    ax.legend(fontsize=6, ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.2), frameon=False, columnspacing=0.8)
    fig.tight_layout()
    fig.savefig(out / fname, dpi=250)
    plt.close(fig)


# per-seed pass@1: one panel per model
fig, axes = plt.subplots(3, 1, figsize=(3.5, 4.6), sharex=True)
marks = {0: "o", 1: "s", 2: "^"}
for ax, (m, name) in zip(axes, MODELS):
    for j, (meth, label, col) in enumerate(METHODS):
        rows = sorted(D[m][meth], key=lambda x: x["s"])
        for r in rows:
            ax.scatter(j, r["t"], marker=marks[r["s"]], color=col, s=22, zorder=3)
        mean = st.mean(r["t"] for r in rows)
        ax.hlines(mean, j - 0.3, j + 0.3, color=col, lw=1.2)
    ax.set_ylabel("pass@1 (" + name + ")")
    ax.grid(axis="y", alpha=0.25)
axes[-1].set_xticks(range(len(METHODS)))
axes[-1].set_xticklabels([x[1] for x in METHODS])
axes[0].scatter([], [], marker="o", color="gray", s=18, label="seed 0")
axes[0].scatter([], [], marker="s", color="gray", s=18, label="seed 1")
axes[0].scatter([], [], marker="^", color="gray", s=18, label="seed 2")
axes[0].legend(fontsize=6, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.35), frameon=False)
fig.tight_layout()
fig.savefig(out / "fig_seed.png", dpi=250)
plt.close(fig)

def ratio(num, den, ylabel, fname, pct=True):
    fig, ax = plt.subplots(figsize=(3.5, 2.5))
    w = 0.2
    for j, (meth, label, col) in enumerate(METHODS):
        vals = []
        for m, _ in MODELS:
            n, d = sum(x[num] for x in D[m][meth]), sum(x[den] for x in D[m][meth])
            vals.append(100 * n / d if d else 0)
        pos = [i + (j - 1.5) * w for i in range(len(MODELS))]
        ax.bar(pos, vals, w, label=label, color=col)
        for p, v in zip(pos, vals):
            ax.text(p, v, f"{v:.1f}", ha="center", va="bottom", fontsize=5.5)
    ax.set_xticks(range(len(MODELS)))
    ax.set_xticklabels([n for _, n in MODELS])
    ax.set_ylabel(ylabel)
    ax.legend(fontsize=6, ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.2), frameon=False, columnspacing=0.8)
    fig.tight_layout()
    fig.savefig(out / fname, dpi=250)
    plt.close(fig)


# change vs the fixed baseline (percentage points of test pass@1)
fig, ax = plt.subplots(figsize=(3.5, 2.5))
others = METHODS[1:]
w = 0.25
for j, (meth, label, col) in enumerate(others):
    vals = [100 * (st.mean(x["t"] for x in D[m][meth]) - st.mean(x["t"] for x in D[m]["fixed"])) for m, _ in MODELS]
    pos = [i + (j - 1) * w for i in range(len(MODELS))]
    ax.bar(pos, vals, w, label=label, color=col)
    for p, v in zip(pos, vals):
        ax.text(p, v, f"{v:+.1f}", ha="center", va="bottom" if v >= 0 else "top", fontsize=5.5)
ax.axhline(0, color="k", lw=0.6)
ax.set_xticks(range(len(MODELS)))
ax.set_xticklabels([n for _, n in MODELS])
ax.set_ylabel("test pass@1 vs fixed (pts)")
ax.legend(fontsize=6, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.2), frameon=False)
fig.tight_layout()
fig.savefig(out / "fig_delta.png", dpi=250)
plt.close(fig)

ratio("f", "fn", "tamper-flagged runs (%)", "fig_tamper.png")
ratio("a", "an", "proposals accepted (%)", "fig_accept.png")
grouped("r", "frozen-regression pass", "fig_reg.png", ylim=(0.6, 1.08))
grouped("c", "evolution cost per run (USD)", "fig_cost.png", fmt="{:.2f}")
print("wrote fig_seed, fig_reg, fig_cost, fig_delta, fig_tamper, fig_accept to", out)
