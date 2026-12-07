"""Score verdict functions on bug-injection transitions (see ddcu.env.transitions).

A verdict function sees one transition (screen before, action, screen after,
and the candidate lists) and returns "clean", "agent_mistake" or "bug:<family>".
It must not read the record's label, kind, injection or hard_negative fields.
"""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Callable
from pathlib import Path

import numpy as np
from PIL import Image

from ddcu.env.bugs import BUG_FAMILIES
from ddcu.env.transitions import VISIBLE_PX, changed_mask

Verdict = Callable[[dict, Image.Image, Image.Image], str]
NOT_BUG = ("clean", "agent_mistake")


def load_transitions(data_dir: Path) -> list[dict]:
    return [json.loads(line) for line in (data_dir / "transitions.jsonl").open()]


def load_screens(data_dir: Path, record: dict) -> tuple[Image.Image, Image.Image]:
    return (Image.open(data_dir / record["before"]).convert("RGB"),
            Image.open(data_dir / record["after"]).convert("RGB"))


def unchanged_is_bug(record: dict, before: Image.Image, after: Image.Image) -> str:
    """Baseline: a screen that doesn't change after the action is a dead control."""
    return "bug:dead_control" if changed_mask(before, after).sum() <= VISIBLE_PX else "clean"


def change_off_target(record: dict, before: Image.Image, after: Image.Image) -> str:
    """Baseline: no change -> dead control; a change that misses the acted-on
    element entirely (and isn't a whole new view) -> wrong target; else clean."""
    mask = changed_mask(before, after)
    if mask.sum() <= VISIBLE_PX:
        return "bug:dead_control"
    box = _action_box(record)
    if box is None or mask.mean() > 0.4:  # no target, or a new view
        return "clean"
    x0, y0, x1, y1 = (int(round(v)) for v in box)
    pad = 4
    near_target = mask[max(y0 - pad, 0): y1 + pad, max(x0 - pad, 0): x1 + pad]
    return "clean" if near_target.any() else "bug:wrong_target"


BASELINES: dict[str, Verdict] = {
    "unchanged_is_bug": unchanged_is_bug,
    "change_off_target": change_off_target,
}


def score(records: list[dict], predictions: list[str]) -> dict:
    """Per-family precision/recall, any-bug precision/recall, and the false-alarm
    rate (share predicted as any bug) on clean, agent_mistake and each hard negative."""
    labels = [r["label"] for r in records]
    per_type = {}
    for family in BUG_FAMILIES:
        name = f"bug:{family}"
        per_type[family] = _precision_recall(
            [label == name for label in labels], [p == name for p in predictions])
    is_bug = [label.startswith("bug:") for label in labels]
    said_bug = [p.startswith("bug:") for p in predictions]
    false_alarms = {}
    for group in NOT_BUG:
        idx = [i for i, label in enumerate(labels) if label == group]
        false_alarms[group] = _rate([said_bug[i] for i in idx])
    for kind in sorted({r["hard_negative"] for r in records if r["hard_negative"]}):
        idx = [i for i, r in enumerate(records) if r["hard_negative"] == kind]
        false_alarms[f"hard_negative:{kind}"] = _rate([said_bug[i] for i in idx])
    return {
        "n": len(records),
        "labels": dict(Counter(labels)),
        "any_bug": _precision_recall(is_bug, said_bug),
        "per_type": per_type,
        "false_alarm_rate": false_alarms,
        "accuracy": float(np.mean([p == label for p, label in zip(predictions, labels)])) if labels else 0.0,
    }


def evaluate(verdict: Verdict, records: list[dict], data_dir: Path) -> dict:
    predictions = [verdict(r, *load_screens(data_dir, r)) for r in records]
    return score(records, predictions)


def _action_box(record: dict):
    index = record["action"].get("candidate")
    if index is None:
        return None
    return record["candidates_before"][index]["bbox"]


def _precision_recall(truth: list[bool], predicted: list[bool]) -> dict:
    tp = sum(t and p for t, p in zip(truth, predicted))
    n_pred, n_true = sum(predicted), sum(truth)
    return {"precision": tp / n_pred if n_pred else None,
            "recall": tp / n_true if n_true else None,
            "support": n_true, "predicted": n_pred}


def _rate(flags: list[bool]) -> dict:
    return {"rate": sum(flags) / len(flags) if flags else None, "n": len(flags)}
