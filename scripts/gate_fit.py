"""S4: fit decide temperature and the learned gate on labelled states (CPU only).

Reads feature files from scripts/gate_label.py. Every reported number is
out-of-fold: folds hold out whole (task, seed) episodes. The saved temperature and
gate are then refit on all rows.

    uv run scripts/gate_fit.py --features data/gate/sft-a_val.jsonl --out checkpoints/gate/sft-a
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from ddcu.eval.metrics import expected_calibration_error
from ddcu.gate.calibration import calibration_report, fit_temperature, max_probs, save_temperature
from ddcu.gate.features import FEATURE_NAMES, episode_key, feature_matrix, load_rows
from ddcu.gate.model import cross_val_predict, fit_gate, fold_of
from ddcu.gate.routing import accuracy_at_budget, auroc, oracle, pick_threshold, random_accuracy, routing_curve

BUDGETS = (0.0, 0.05, 0.1, 0.15, 0.2, 0.3, 0.5, 1.0)


def oof_calibrated_confidence(rows: list[dict], folds: int) -> tuple[list[float], list[float]]:
    """Max prob of each row under a temperature fitted on the other folds."""
    fold = [fold_of(episode_key(r), folds) for r in rows]
    confs, temps = [0.0] * len(rows), []
    for k in range(folds):
        train = [r for r, f in zip(rows, fold) if f != k]
        test = [i for i, f in enumerate(fold) if f == k]
        if not test:
            continue
        t = fit_temperature([r["logits"] for r in train], [r["gold"] for r in train])
        temps.append(t)
        for i, c in zip(test, max_probs([rows[i]["logits"] for i in test], t)):
            confs[i] = c
    return confs, temps


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--features", type=Path, nargs="+", required=True)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--l2", type=float, default=0.01)
    parser.add_argument("--cost", type=float, default=0.05,
                        help="accuracy given up per unit escalated fraction when picking the gate threshold")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    rows = load_rows(args.features)
    logits, gold = [r["logits"] for r in rows], [r["gold"] for r in rows]
    correct = np.array([r["decide_correct"] for r in rows])

    # --- calibration ---
    temperature = fit_temperature(logits, gold)
    raw_conf = np.array(max_probs(logits))
    cal_conf, fold_temps = oof_calibrated_confidence(rows, args.folds)
    calibration = {
        "n": len(rows),
        "before": calibration_report(logits, gold),
        "after_in_sample": calibration_report(logits, gold, temperature),
        "after_out_of_fold_ece": expected_calibration_error(cal_conf, correct.tolist()),
        "fold_temperatures": fold_temps,
    }
    save_temperature(temperature, args.out / "temperature.json", **calibration)

    # --- gate (rows with a reason label only) ---
    routed = [r for r in rows if r["reason_correct"] is not None]
    keep = np.array([r["reason_correct"] is not None for r in rows])
    d = correct[keep]
    rc = np.array([r["reason_correct"] for r in routed], dtype=bool)
    x, names = feature_matrix(routed), list(FEATURE_NAMES)
    groups = [episode_key(r) for r in routed]
    gate_oof = cross_val_predict(x, ~d, names, groups, args.folds, args.l2)

    scores = {
        "raw_conf": 1 - raw_conf[keep],
        "calibrated_conf": 1 - np.array(cal_conf)[keep],
        "gate": gate_oof,
    }
    curves = {name: routing_curve(s, d, rc) for name, s in scores.items()}
    table = {name: [accuracy_at_budget(c, b) for b in BUDGETS] for name, c in curves.items()}
    table["random"] = [random_accuracy(b, d, rc) for b in BUDGETS]

    chosen = pick_threshold(curves["gate"], args.cost)
    gate = fit_gate(x, ~d, names, args.l2)
    gate.threshold = chosen["threshold"]
    raw_09 = 1 - raw_conf[keep] >= 0.1
    summary = {
        "n_routed": len(routed),
        "decide_accuracy": float(d.mean()),
        "reason_accuracy": float(rc.mean()),
        "oracle": oracle(d, rc),
        "auroc_decide_wrong": {name: auroc(s, ~d) for name, s in scores.items()},
        "raw_conf_below_0.9": {"escalated": float(raw_09.mean()),
                               "accuracy": float(np.where(raw_09, rc, d).mean())},
        "gate_threshold": chosen,
        "budgets": list(BUDGETS),
        "accuracy_at_budget": table,
    }
    gate.save(args.out / "gate.json", cost=args.cost, l2=args.l2, out_of_fold_point=chosen,
              features=[str(p) for p in args.features])
    (args.out / "report.json").write_text(json.dumps({"calibration": calibration, "routing": summary,
                                                      "curves": curves}, indent=2))

    b, a = calibration["before"], calibration["after_in_sample"]
    print(f"temperature {temperature:.3f} (folds {', '.join(f'{t:.2f}' for t in fold_temps)})")
    print(f"NLL {b['nll']:.3f} -> {a['nll']:.3f}   ECE {b['ece']:.3f} -> {a['ece']:.3f} in-sample, "
          f"{calibration['after_out_of_fold_ece']:.3f} out-of-fold   mean conf {b['mean_confidence']:.3f} -> "
          f"{a['mean_confidence']:.3f}   decide acc {b['accuracy']:.3f}")
    print(f"\n{len(routed)} routed states: decide {d.mean():.3f}  reason {rc.mean():.3f}  "
          f"oracle {summary['oracle']['accuracy']:.3f} at {summary['oracle']['escalated']:.2f} escalated")
    print("AUROC for decide-wrong: " + "  ".join(f"{k} {v:.3f}" for k, v in summary["auroc_decide_wrong"].items()))
    print("\naccuracy at escalation budget (out-of-fold)")
    print(f"{'budget':>16}" + "".join(f"{bud:>7.2f}" for bud in BUDGETS))
    for name, accs in table.items():
        print(f"{name:>16}" + "".join(f"{acc:>7.3f}" for acc in accs))
    p09 = summary["raw_conf_below_0.9"]
    print(f"\nraw conf < 0.9 cascade: escalates {p09['escalated']:.3f}, accuracy {p09['accuracy']:.3f}")
    print(f"gate threshold {chosen['threshold']:.3f} (cost {args.cost}): escalates {chosen['escalated']:.3f}, "
          f"accuracy {chosen['accuracy']:.3f} -> {args.out}/gate.json")


if __name__ == "__main__":
    main()
