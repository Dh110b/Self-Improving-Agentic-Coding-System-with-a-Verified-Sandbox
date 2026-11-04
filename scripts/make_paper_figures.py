"""Build paper-ready figures and a results table from an experiment folder.

    python scripts/make_paper_figures.py --runs runs/he_real --out runs/he_real/paper_figures

Reads <runs>/<method>/seed*/result.json (written by `python -m sicas experiment`) and writes
four single-column figures (3.4 in wide, 300 dpi, fits a two-column paper) plus results_table.md:

  fig_pass1.png   verified test pass@1 per method (mean, 95% bootstrap CI, per-seed dots)
  fig_cost.png    cost per verified solve (USD) per method
  fig_funnel.png  candidate changes proposed vs accepted per method (what the gate did)
  fig_seed.png    per-seed verified pass@1 (shows seed-to-seed spread)

Requires matplotlib (pip install matplotlib). Numbers come only from the result files; nothing is invented.
"""
from __future__ import annotations

import argparse
import json
import random
import statistics as st
from pathlib import Path

ORDER = ["fixed", "reflexion", "ungated", "gated"]
LABEL = {"fixed": "Fixed", "reflexion": "Reflexion", "ungated": "Ungated", "gated": "Gated (SICAS)"}
COLOR = {"fixed": "#6b7280", "reflexion": "#d97706", "ungated": "#dc2626", "gated": "#2563eb"}


def load(runs: Path) -> dict[str, list[dict]]:
    out: dict[str, list[dict]] = {}
    for m in ORDER:
        files = sorted((runs / m).glob("seed*/result.json"))
        if files:
            out[m] = [json.loads(f.read_text(encoding="utf-8")) for f in files]
    if not out:
        raise SystemExit(f"no result.json files under {runs}/<method>/seed*/")
    return out


def boot_ci(xs: list[float], n: int = 2000, seed: int = 0) -> tuple[float, float]:
    rng = random.Random(seed)
    means = sorted(st.mean(rng.choices(xs, k=len(xs))) for _ in range(n))
    return means[int(0.025 * n)], means[int(0.975 * n) - 1]


def stats(data: dict[str, list[dict]]) -> dict[str, dict]:
    res = {}
    for m, rs in data.items():
        p = [r["final"]["test"]["verified"] for r in rs]
        solved = [sum(1 for x in r["final_runs"]["test"] if x["verified"]) for r in rs]
        usd = [r["test_cost_usd"] for r in rs]
        res[m] = {
            "pass": p,
            "mean": st.mean(p),
            "std": st.pstdev(p) if len(p) > 1 else 0.0,
            "ci": boot_ci(p) if len(p) > 1 else (p[0], p[0]),
            "cost_per_solve": [u / s for u, s in zip(usd, solved) if s],
            "proposed": sum(r["evolution"]["proposed"] for r in rs),
            "accepted": sum(r["evolution"]["accepted"] for r in rs),
            "n_seeds": len(rs),
            "n_test": rs[0]["final"]["test"]["n"],
        }
    return res


def table(s: dict[str, dict]) -> str:
    fx = s.get("fixed", {}).get("mean")
    rows = ["| method | seeds | test pass@1 (mean ± std) | 95% CI | gain vs fixed | proposed | accepted | cost / solve ($) |",
            "|---|---|---|---|---|---|---|---|"]
    for m, v in s.items():
        gain = "-" if fx is None else f"{v['mean'] - fx:+.3f}"
        cps = st.mean(v["cost_per_solve"]) if v["cost_per_solve"] else float("nan")
        rows.append(f"| {LABEL[m]} | {v['n_seeds']} | {v['mean']:.3f} ± {v['std']:.3f} | "
                    f"[{v['ci'][0]:.2f}, {v['ci'][1]:.2f}] | {gain} | {v['proposed']} | {v['accepted']} | {cps:.4f} |")
    return "\n".join(rows) + "\n"


def figures(s: dict[str, dict], out: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.family": "serif", "font.size": 8, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.grid": True, "grid.alpha": 0.25})
    ms = list(s)
    x = range(len(ms))
    names = [LABEL[m] for m in ms]
    cols = [COLOR[m] for m in ms]

    def save(fig, name):
        fig.tight_layout()
        fig.savefig(out / name, dpi=300)
        plt.close(fig)

    fig, ax = plt.subplots(figsize=(3.4, 2.5))
    means = [s[m]["mean"] for m in ms]
    err = [[s[m]["mean"] - s[m]["ci"][0] for m in ms], [s[m]["ci"][1] - s[m]["mean"] for m in ms]]
    ax.bar(x, means, yerr=err, color=cols, capsize=3, width=0.6)
    for i, m in enumerate(ms):
        ax.scatter([i] * len(s[m]["pass"]), s[m]["pass"], c="k", s=8, zorder=3)
    ax.set_xticks(list(x), names, rotation=20)
    ax.set_ylabel("Verified test pass@1")
    ax.set_ylim(0, 1)
    save(fig, "fig_pass1.png")

    fig, ax = plt.subplots(figsize=(3.4, 2.5))
    ax.bar(x, [st.mean(s[m]["cost_per_solve"]) if s[m]["cost_per_solve"] else 0 for m in ms], color=cols, width=0.6)
    ax.set_xticks(list(x), names, rotation=20)
    ax.set_ylabel("Cost per verified solve (USD)")
    save(fig, "fig_cost.png")

    fig, ax = plt.subplots(figsize=(3.4, 2.5))
    w = 0.38
    ax.bar([i - w / 2 for i in x], [s[m]["proposed"] for m in ms], w, label="Proposed", color="#9ca3af")
    ax.bar([i + w / 2 for i in x], [s[m]["accepted"] for m in ms], w, label="Accepted", color="#2563eb")
    ax.set_xticks(list(x), names, rotation=20)
    ax.set_ylabel("Candidate changes (all seeds)")
    ax.legend(frameon=False)
    save(fig, "fig_funnel.png")

    fig, ax = plt.subplots(figsize=(3.4, 2.5))
    for m in ms:
        ax.plot(range(len(s[m]["pass"])), s[m]["pass"], marker="o", label=LABEL[m], color=COLOR[m])
    ax.set_xticks(range(max(v["n_seeds"] for v in s.values())))
    ax.set_xlabel("Seed")
    ax.set_ylabel("Verified test pass@1")
    ax.set_ylim(0, 1)
    ax.legend(frameon=False, fontsize=6)
    save(fig, "fig_seed.png")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", default="runs/he_real", help="experiment folder (contains <method>/seed*/result.json)")
    ap.add_argument("--out", default=None, help="output folder (default <runs>/paper_figures, git-ignored)")
    a = ap.parse_args()
    out = Path(a.out) if a.out else Path(a.runs) / "paper_figures"
    out.mkdir(parents=True, exist_ok=True)
    s = stats(load(Path(a.runs)))
    (out / "results_table.md").write_text(table(s), encoding="utf-8")
    figures(s, out)
    print(f"wrote results_table.md and 4 figures to {out}/")


if __name__ == "__main__":
    main()
