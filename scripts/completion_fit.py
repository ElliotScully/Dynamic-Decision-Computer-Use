"""Fit the task-complete head (ddcu.gate.completion) on scripts/completion_label.py features.

    uv run scripts/completion_fit.py data/completion/sft-f_0.jsonl data/completion/sft-f_1.jsonl \
        --out checkpoints/completion/sft-f.json

Cross-validates with whole apps held out per fold and prints, per threshold, the share of
complete screens it stops on (recall), the share of incomplete screens it would stop on (false
stops) and that share on the screen right before an oracle episode's final step (the hardest
negative). The same numbers for the model's own DONE (argmax) are the baseline. The head is then
refitted on everything and saved with the chosen threshold.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from ddcu.gate.completion import head_input, head_names
from ddcu.gate.features import hidden_path, load_rows
from ddcu.gate.model import cross_val_predict, fit_gate

THRESHOLDS = (0.3, 0.5, 0.7, 0.8, 0.9, 0.95, 0.98)


def load(paths: list[Path]) -> tuple[list[dict], np.ndarray]:
    rows, hidden = [], []
    for path in paths:
        rows += load_rows([path])
        hidden.append(np.load(hidden_path(path)).astype(np.float64))
    return rows, np.concatenate(hidden)


def before_end(rows: list[dict]) -> np.ndarray:
    """Oracle states one step before their episode's complete (final) state."""
    final = {(r["task"], r["seed"]): r["step"] for r in rows if r["source"] == "factory" and r["complete"]}
    return np.array([r["source"] == "factory" and not r["complete"]
                     and final.get((r["task"], r["seed"])) == r["step"] + 1 for r in rows])


def rates(stop: np.ndarray, y: np.ndarray, hard: np.ndarray) -> str:
    return (f"recall {stop[y].mean():6.1%}  false stops {stop[~y].mean():6.2%}  "
            f"before-final {stop[hard].mean():6.1%}")


def auroc(p: np.ndarray, y: np.ndarray) -> float:
    order = np.argsort(p)
    ranks = np.empty(len(p))
    ranks[order] = np.arange(1, len(p) + 1)
    n_pos, n_neg = y.sum(), (~y).sum()
    return float((ranks[y].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("features", type=Path, nargs="+")
    parser.add_argument("--l2", type=float, nargs="+", default=[0.001, 0.01, 0.1])
    parser.add_argument("--max-false-stops", type=float, default=0.005,
                        help="pick the lowest threshold whose cross-validated false-stop rate is below this")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    rows, hidden = load(args.features)
    x = np.stack([head_input(h, r["features"], r["p_done"]) for h, r in zip(hidden, rows)])
    y = np.array([r["complete"] for r in rows])
    hard = before_end(rows)
    apps = [r["task"] for r in rows]
    names = head_names(hidden.shape[1])
    print(f"{len(rows)} states, {y.sum()} complete, {hard.sum()} before-final; held out by app (5 folds)")
    own_done = np.array([r["features"]["top_is_done"] > 0 for r in rows])
    print(f"model's own DONE      {rates(own_done, y, hard)}")

    best = None
    for l2 in args.l2:
        p = cross_val_predict(x, y.astype(float), names, apps, l2=l2)
        print(f"\nl2 {l2}: AUROC {auroc(p, y):.4f}")
        for t in THRESHOLDS:
            stop = p >= t
            print(f"  threshold {t:<5} {rates(stop, y, hard)}")
            if stop[~y].mean() <= args.max_false_stops:
                score = (stop[y].mean(), -stop[~y].mean())
                if best is None or score > best[0]:
                    best = (score, l2, t)
    if best is None:
        raise SystemExit("no threshold meets --max-false-stops")
    _, l2, threshold = best
    head = fit_gate(x, y.astype(float), names, l2=l2)
    head.threshold = threshold
    head.save(args.out, l2=l2, states=len(rows), features=[str(f) for f in args.features])
    print(f"\nsaved {args.out}: l2 {l2}, threshold {threshold}")


if __name__ == "__main__":
    main()
