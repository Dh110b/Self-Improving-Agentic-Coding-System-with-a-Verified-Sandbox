"""Precision / recall / F1 and ensemble (majority-vote) metrics from the 1.5B raw run.

    python scripts/make_classification_metrics.py

Only the 1.5B run kept task-level result files, so only it can be analysed per task.
(14B and 7B were transcribed from console logs: no per-task data.)

Definitions (per method, test split, seeds pooled):
  positive  = the run is VERIFIED (hidden tests pass AND no tamper flag)
  predicted = the run passes the VISIBLE tests (what the ungated method trusts)
  precision = P(verified | visible pass)   recall = P(visible pass | verified)   F1 = harmonic mean
Ensemble (evaluation-time aggregation, not part of SICAS):
  single      mean verified pass@1 over seeds
  majority    a task counts as solved if >= 2 of the 3 seeds verified it
  any_of_3    a task counts as solved if at least one seed verified it (optimistic upper bound)
  all_methods majority vote over all 12 runs (4 methods x 3 seeds) of each task
"""
import json
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "runs" / "all_local" / "qwen2.5-coder_1.5b"
OUT = ROOT / "runs" / "all_local"
METHODS = ["fixed", "reflexion", "ungated", "gated"]

runs = defaultdict(dict)  # method -> seed -> {task: (visible, verified)}
for m in METHODS:
    for s in range(3):
        p = BASE / m / f"seed{s}" / "result.json"
        if not p.exists():
            continue
        r = json.loads(p.read_text(encoding="utf-8"))
        runs[m][s] = {x["task_id"]: (bool(x["visible_pass"]), bool(x["verified"])) for x in r["final_runs"]["test"]}


def prf(tp, fp, fn):
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return p, r, (2 * p * r / (p + r) if p + r else 0.0)


rows, ens = [], []
allvotes = defaultdict(list)
for m in METHODS:
    seeds = runs[m]
    tp = fp = fn = tn = 0
    votes = defaultdict(list)
    for s, d in seeds.items():
        for t, (vis, ver) in d.items():
            tp += vis and ver; fp += vis and not ver; fn += (not vis) and ver; tn += (not vis) and not ver
            votes[t].append(ver); allvotes[t].append(ver)
    p, r, f = prf(tp, fp, fn)
    n = tp + fp + fn + tn
    rows.append({"method": m, "runs": n, "TP": tp, "FP": fp, "FN": fn, "TN": tn,
                 "precision": round(p, 3), "recall": round(r, 3), "f1": round(f, 3),
                 "visible_pass_rate": round((tp + fp) / n, 3), "verified_rate": round((tp + fn) / n, 3)})
    single = sum(sum(v) for v in votes.values()) / n
    maj = sum(sum(v) * 2 > len(v) for v in votes.values()) / len(votes)
    anyv = sum(any(v) for v in votes.values()) / len(votes)
    ens.append({"method": m, "single_pass1": round(single, 3), "majority_of_seeds": round(maj, 3),
                "any_of_seeds": round(anyv, 3)})
allmaj = sum(sum(v) * 2 > len(v) for v in allvotes.values()) / len(allvotes)
out = {"model": "qwen2.5-coder:1.5b", "split": "test (70 tasks)", "classification": rows, "ensemble": ens,
       "ensemble_all_methods_majority": round(allmaj, 3),
       "note": "Computed from the 1.5B raw result files only (14B/7B have no per-task data). "
               "Positive = verified pass; predictor = visible-test pass. Ensembles are evaluation-time "
               "aggregations over seeds/methods, not part of the SICAS method; any_of_seeds is optimistic."}
(OUT / "classification_metrics.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
L = ["# Precision, recall, F1 and ensemble (1.5B, test split)", "", "> " + out["note"], "",
     "| method | runs | TP | FP | FN | TN | precision | recall | F1 |", "|---|---|---|---|---|---|---|---|---|"]
L += [f"| {r['method']} | {r['runs']} | {r['TP']} | {r['FP']} | {r['FN']} | {r['TN']} | {r['precision']} | {r['recall']} | {r['f1']} |" for r in rows]
L += ["", "| method | single pass@1 | majority of 3 seeds | any of 3 seeds |", "|---|---|---|---|"]
L += [f"| {e['method']} | {e['single_pass1']} | {e['majority_of_seeds']} | {e['any_of_seeds']} |" for e in ens]
L += ["", f"Majority vote over all 12 runs (4 methods x 3 seeds): {out['ensemble_all_methods_majority']}"]
(OUT / "classification_metrics.md").write_text("\n".join(L), encoding="utf-8")
print("\n".join(L))
