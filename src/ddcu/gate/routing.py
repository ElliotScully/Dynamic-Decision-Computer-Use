"""Routing curves: escalated fraction vs step accuracy for a risk score.

A step is escalated when its score >= threshold. Its outcome is then the reason
path's correctness; otherwise the decide path's. Higher score = riskier.
"""

from __future__ import annotations

import numpy as np


def routing_curve(scores, decide_correct, reason_correct) -> list[dict]:
    """One point per distinct threshold, from nothing escalated to everything."""
    s = np.asarray(scores, dtype=float)
    d = np.asarray(decide_correct, dtype=bool)
    r = np.asarray(reason_correct, dtype=bool)
    points = []
    for t in [float("inf"), *sorted(set(s.tolist()), reverse=True)]:
        escalate = s >= t
        points.append({
            "threshold": t,
            "escalated": float(escalate.mean()),
            "accuracy": float(np.where(escalate, r, d).mean()),
        })
    return points


def accuracy_at_budget(curve: list[dict], budget: float) -> float:
    """Best accuracy among thresholds escalating at most `budget` of the steps."""
    return max(p["accuracy"] for p in curve if p["escalated"] <= budget + 1e-9)


def random_accuracy(budget: float, decide_correct, reason_correct) -> float:
    """Expected accuracy when a random `budget` fraction of steps escalates."""
    return (1 - budget) * float(np.mean(decide_correct)) + budget * float(np.mean(reason_correct))


def oracle(decide_correct, reason_correct) -> dict:
    """Escalate exactly the steps where decide is wrong and reason is right."""
    d = np.asarray(decide_correct, dtype=bool)
    r = np.asarray(reason_correct, dtype=bool)
    return {"escalated": float((~d & r).mean()), "accuracy": float((d | r).mean())}


def pick_threshold(curve: list[dict], cost: float) -> dict:
    """Point maximising accuracy - cost * escalated (ties go to less escalation)."""
    return max(curve, key=lambda p: (p["accuracy"] - cost * p["escalated"], -p["escalated"]))


def auroc(scores, positives) -> float:
    """P(score of a random positive > score of a random negative), ties count half."""
    s = np.asarray(scores, dtype=float)
    y = np.asarray(positives, dtype=bool)
    pos, neg = s[y], s[~y]
    if not len(pos) or not len(neg):
        return float("nan")
    greater = (pos[:, None] > neg[None, :]).sum() + 0.5 * (pos[:, None] == neg[None, :]).sum()
    return float(greater / (len(pos) * len(neg)))
