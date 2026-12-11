"""Draw the verification-gated loop diagram (fig_flow.png) with safe margins."""
import sys
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

plt.rcParams["font.family"] = "serif"
fig, ax = plt.subplots(figsize=(8.5, 8.9), dpi=100)
ax.set_xlim(0, 100); ax.set_ylim(0, 105); ax.axis("off")
EDGE = "#2f2f3f"

def box(cx, cy, w, h, text, fc):
    ax.add_patch(FancyBboxPatch((cx - w / 2, cy - h / 2), w, h, boxstyle="round,pad=0,rounding_size=2.2",
                                fc=fc, ec=EDGE, lw=2))
    ax.text(cx, cy, text, ha="center", va="center", fontsize=13)

def arrow(p, q, **kw):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=16, lw=2, color=EDGE,
                                 shrinkA=0, shrinkB=0, **kw))

W, H, CX = 60, 9, 56
ys = [97, 84, 71, 58, 45]
box(CX, ys[0], W, H, "Start: initial scaffold $s_0$,\nsplits train / val / test / regression", "#f4f4f4")
box(CX, ys[1], W, H, "1. SOLVE: run $s$ on train tasks\nin Docker sandbox", "#e8eef8")
box(CX, ys[2], W, H, "2. REFLECT: failed trajectories\n" r"$\rightarrow$ candidate diffs $\Delta$ (train only)", "#e8eef8")
box(CX, ys[3], W, H, "3. VERIFY: fresh sandbox, hidden tests,\nsecret nonce on val / reg / train", "#e8eef8")
box(CX, ys[4], W, H, "4. GATE: G1 val gain, G2 no regression,\nG3 no tamper and clean diff scan", "#fff2cc")
for a, b in zip(ys[:-1], ys[1:]):
    arrow((CX, a - H / 2), (CX, b + H / 2))
box(33, 24, 36, 10, r"ACCEPT: $s \leftarrow s'$," "\narchive (versioned)", "#d4ecd9")
box(79, 24, 36, 10, "REJECT: keep $s$,\narchive with reasons", "#f8d7da")
arrow((CX - 8, ys[4] - H / 2), (36, 29)); ax.text(41, 36, "pass", color="#b00000", fontsize=13, ha="center")
arrow((CX + 8, ys[4] - H / 2), (76, 29)); ax.text(73, 36, "fail", color="#b00000", fontsize=13, ha="center")
box(CX, 6, 68, 8, "After $G$ generations: score $s_G$ once on test split", "#f4f4f4")
arrow((33, 19), (45, 10)); arrow((79, 19), (68, 10))
# loop back: from the top of the ACCEPT box up and into SOLVE
ax.plot([20, 20], [29, 84], ls=(0, (4, 3)), lw=2, color=EDGE)
arrow((20, 84), (CX - W / 2, 84))
ax.text(12, 56, "next\ngeneration", rotation=90, ha="center", va="center", fontsize=13, color="#44445a")
out = Path(sys.argv[1] if len(sys.argv) > 1 else "fig_flow.png")
fig.savefig(out, dpi=100, facecolor="white", bbox_inches="tight", pad_inches=0.25)
print("wrote", out)
