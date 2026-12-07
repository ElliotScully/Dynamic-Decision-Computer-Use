"""Gate features (SPEC §3.5) and the feature files written by ddcu.gate.labels.

`state_features` turns a decide readout into the gate's inputs. It uses the raw
label logits (temperature 1), so the features do not depend on the calibration
temperature the backbone is configured with.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import torch

from ddcu.types import ActionType, Observation

FEATURE_NAMES = (
    "max_prob",
    "entropy",
    "norm_entropy",
    "margin",
    "logit_margin",
    "n_choices",
    "step",
    "n_candidates",
    "n_text_options",
    "top_is_type",
    "top_is_done",
)


def state_features(logits: torch.Tensor, choices: list, obs: Observation) -> dict[str, float]:
    """Task-agnostic gate inputs from the raw decide label logits and the observation."""
    probs = logits.float().softmax(-1)
    log_probs = logits.float().log_softmax(-1)
    n = len(choices)
    top_p, top_i = probs.topk(min(2, n))
    top_z = logits.float().topk(min(2, n)).values
    entropy = float(-(probs * log_probs).sum())
    top_action = choices[int(top_i[0])].action
    return {
        "max_prob": float(top_p[0]),
        "entropy": entropy,
        "norm_entropy": entropy / math.log(n) if n > 1 else 0.0,
        "margin": float(top_p[0] - top_p[1]) if n > 1 else 1.0,
        "logit_margin": float(top_z[0] - top_z[1]) if n > 1 else 0.0,
        "n_choices": float(n),
        "step": float(obs.step),
        "n_candidates": float(len(obs.candidates)),
        "n_text_options": float(len(obs.text_options)),
        "top_is_type": float(top_action.type == ActionType.TYPE),
        "top_is_done": float(top_action.type == ActionType.DONE),
    }


# --- feature files -------------------------------------------------------------
# <name>.jsonl holds one row per state; <name>.hidden.npy the aligned hidden states.

def hidden_path(path: Path) -> Path:
    return Path(path).with_suffix(".hidden.npy")


def save_rows(rows: list[dict], hidden: list[np.ndarray], path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    if hidden:
        np.save(hidden_path(path), np.stack(hidden))


def load_rows(paths: list[Path]) -> list[dict]:
    rows = []
    for path in paths:
        rows += [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
    return rows


def feature_matrix(rows: list[dict], names: tuple[str, ...] = FEATURE_NAMES) -> np.ndarray:
    return np.array([[row["features"][name] for name in names] for row in rows], dtype=np.float64)


def episode_key(row: dict) -> str:
    return f"{row['task']}_{row['seed']}"
