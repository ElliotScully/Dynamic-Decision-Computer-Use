"""Calibration metrics for the decide head."""

from __future__ import annotations

from ddcu.env.tasks import TASK_GROUPS
from ddcu.types import EpisodeResult


def expected_calibration_error(
    confidences: list[float], correct: list[bool], bins: int = 10
) -> float:
    """Standard equal-width-bin ECE."""
    if not confidences:
        return 0.0
    total = 0.0
    for b in range(bins):
        lo, hi = b / bins, (b + 1) / bins
        idx = [i for i, c in enumerate(confidences) if lo < c <= hi or (b == 0 and c == 0)]
        if idx:
            acc = sum(correct[i] for i in idx) / len(idx)
            conf = sum(confidences[i] for i in idx) / len(idx)
            total += len(idx) / len(confidences) * abs(acc - conf)
    return total


def first_step_calibration(results: list[EpisodeResult], group: str = "evaluation") -> dict:
    """ECE of the first decision on single-step-style tasks.

    We have no per-step oracle yet, so this uses episodes from `group` (tasks a
    single correct click solves) and treats "solved in exactly one step" as the
    first decision being correct. It is a proxy, not a true step-level ECE.
    """
    picked = [r for r in results if TASK_GROUPS.get(r.task_name) == group and r.decisions]
    confs = [r.decisions[0].confidence for r in picked]
    correct = [r.success and len(r.decisions) == 1 for r in picked]
    return {
        "n": len(picked),
        "ece": expected_calibration_error(confs, correct),
        "mean_confidence": sum(confs) / len(confs) if confs else 0.0,
        "first_step_accuracy": sum(correct) / len(correct) if correct else 0.0,
    }
