"""Task-complete head: P(the task is done on this screen), from the decide readout.

A logistic regression (ddcu.gate.model.fit_gate) over the readout's last-layer hidden state,
the gate's confidence features and the decide path's own P(DONE). It is fitted beside a frozen
model (scripts/completion_fit.py on features from scripts/completion_label.py), so the model's
weights stay as they are. `CompletionPolicy` (ddcu.model.policies) answers DONE when the head's
probability reaches its threshold and otherwise takes the best non-DONE choice, so stopping no
longer depends on DONE winning among the action choices.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from ddcu.gate.features import FEATURE_NAMES
from ddcu.gate.model import Gate

SCALAR_FEATURES = (*FEATURE_NAMES, "p_done")


def head_names(hidden_size: int) -> list[str]:
    return [f"h{i}" for i in range(hidden_size)] + list(SCALAR_FEATURES)


def head_input(hidden: np.ndarray, features: dict[str, float], p_done: float) -> np.ndarray:
    """One row of the head's input: hidden state, then the scalar features."""
    scalars = [features[name] for name in FEATURE_NAMES] + [p_done]
    return np.concatenate([np.asarray(hidden, dtype=np.float64), np.array(scalars, dtype=np.float64)])


def load_head(path: Path, threshold: float | None = None) -> Gate:
    """A fitted head (ddcu.gate.model.Gate over `head_names`), optionally with another threshold."""
    head = Gate.load(path)
    if threshold is not None:
        head.threshold = threshold
    return head
