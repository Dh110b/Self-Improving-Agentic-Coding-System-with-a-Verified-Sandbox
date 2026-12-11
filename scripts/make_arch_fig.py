"""Draw the Qwen2.5-Coder architecture figure (fig_arch.png) from Table 1 of the Qwen2.5-Coder Technical Report
(arXiv 2409.12186): per-size layers, hidden size, query/KV heads, intermediate size, tying, vocabulary and tokens.

    python scripts/make_arch_fig.py
"""
import shutil
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

plt.rcParams["font.family"] = "serif"
EDGE = "#2f2f3f"
fig, ax = plt.subplots(figsize=(7.0, 4.3), dpi=200)
ax.set_xlim(0, 106)
ax.set_ylim(0, 62)
ax.axis("off")


def box(x, y, w, h, text, fc, fs=8.5, lw=1.6):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.4", fc=fc, ec=EDGE, lw=lw))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs)


def arrow(x, y0, y1):
    ax.add_patch(FancyArrowPatch((x, y0), (x, y1), arrowstyle="-|>", mutation_scale=11, lw=1.5, color=EDGE,
                                 shrinkA=0, shrinkB=0))


# left: the model
box(2, 53, 44, 7, "Input tokens (vocabulary 151,646)\nspecial: FIM, repo name, file separator", "#f4f4f4", 7.5)
arrow(24, 53, 49.5)
box(2, 43.5, 44, 6, "Embedding (hidden size H)", "#e8eef8")
arrow(24, 43.5, 40)
ax.add_patch(FancyBboxPatch((2, 14), 44, 26, boxstyle="round,pad=0,rounding_size=1.4", fc="#fbfbfd", ec=EDGE, lw=2))
ax.text(4, 37.3, "N x Transformer block", fontsize=8.5, fontweight="bold", va="center")
box(5, 26.5, 38, 8, "Self-attention\nQ heads / KV heads, head size 128\nRoPE (base 10^6, YARN to 128K)", "#e3f1e6", 7.2)
box(5, 17, 38, 7, "Feed-forward (intermediate size I)", "#fff2cc", 7.6)
arrow(24, 26.5, 24.2)
arrow(24, 14, 10.5)
box(2, 3.5, 44, 6.5, "Output head (shares the embedding\nin the 1.5B model only)", "#f8d7da", 7.5)

# right: the three sizes (Table 1 of the report)
rows = [("", "1.5B", "7B", "14B"),
        ("Layers N", "28", "28", "48"),
        ("Hidden size H", "1,536", "3,584", "5,120"),
        ("Q heads / KV heads", "12 / 2", "28 / 4", "40 / 8"),
        ("Head size", "128", "128", "128"),
        ("Intermediate I", "8,960", "18,944", "13,824"),
        ("Tied embedding", "yes", "no", "no"),
        ("Vocabulary", "151,646", "151,646", "151,646"),
        ("Trained tokens", "5.5T", "5.5T", "5.5T")]
x0, y0, rh = 52, 58, 5.2
cx = [52, 83, 94, 104]
for i, r in enumerate(rows):
    y = y0 - i * rh
    if i == 0:
        ax.add_patch(plt.Rectangle((51, y - 2.2), 53, 4.6, fc="#4f81bd", ec="none"))
    elif i % 2 == 0:
        ax.add_patch(plt.Rectangle((51, y - 2.2), 53, 4.6, fc="#e9edf4", ec="none"))
    for j, t in enumerate(r):
        ax.text(cx[j] + (0 if j == 0 else 0), y, t, fontsize=7.6, ha="left" if j == 0 else "right",
                va="center", color="white" if i == 0 else "black", fontweight="bold" if i == 0 else "normal")
ax.text(51, 8.2, "Derived from Qwen2.5. Three training stages: file-level pretraining (8K),\n"
        "repo-level pretraining (32K, 128K with YARN), instruction tuning.\n"
        "Data mixture: 70% code, 20% text, 10% math, 92 programming languages.",
        fontsize=6.6, va="top")
ax.text(51, 0.2, "Source: Qwen2.5-Coder Technical Report (arXiv 2409.12186), Table 1.", fontsize=5.8, color="#555555")
out = Path("IEEE/paper/figures/fig_arch.png")
fig.savefig(out, dpi=200, facecolor="white", bbox_inches="tight", pad_inches=0.12)
for d in ("IEEE/presentations/assets", "research paper/figures"):
    if Path(d).exists():
        shutil.copy(out, Path(d) / "fig_arch.png")
print("wrote", out)
