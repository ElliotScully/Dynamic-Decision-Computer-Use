"""Learned gate: logistic regression predicting P(decide answer is wrong).

Logistic regression on standardised features rather than an MLP: the held-out
data is a few hundred states with a few dozen decide errors, and the gate's job
is ranking states by risk, which a linear model over confidence features does
well without overfitting. The fitted gate is a small JSON file and needs only
numpy at inference.
"""

from __future__ import annotations

import json
import zlib
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch


@dataclass
class Gate:
    feature_names: list[str]
    mean: list[float]
    std: list[float]
    weights: list[float]
    bias: float
    threshold: float = 0.5  # escalate when P(wrong) >= threshold

    def p_wrong_matrix(self, x: np.ndarray) -> np.ndarray:
        z = (x - np.array(self.mean)) / np.array(self.std) @ np.array(self.weights) + self.bias
        return 1.0 / (1.0 + np.exp(-z))

    def p_wrong(self, features: dict[str, float]) -> float:
        x = np.array([[features[name] for name in self.feature_names]])
        return float(self.p_wrong_matrix(x)[0])

    def escalate(self, features: dict[str, float]) -> bool:
        return self.p_wrong(features) >= self.threshold

    def save(self, path: Path, **info) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps({**asdict(self), "info": info}, indent=2))

    @classmethod
    def load(cls, path: Path) -> Gate:
        data = json.loads(Path(path).read_text())
        data.pop("info", None)
        return cls(**data)


def fit_gate(x: np.ndarray, wrong: np.ndarray, names: list[str], l2: float = 0.01) -> Gate:
    """L2-regularised logistic regression (LBFGS) on standardised features."""
    mean = x.mean(0)
    std = x.std(0)
    std[std == 0] = 1.0  # constant features get weight ~0 from the L2 term
    xs = torch.tensor((x - mean) / std)
    y = torch.tensor(wrong, dtype=torch.float64)
    w = torch.zeros(x.shape[1], dtype=torch.float64, requires_grad=True)
    b = torch.zeros((), dtype=torch.float64, requires_grad=True)
    optimizer = torch.optim.LBFGS([w, b], max_iter=200, line_search_fn="strong_wolfe")

    def closure():
        optimizer.zero_grad()
        loss = torch.nn.functional.binary_cross_entropy_with_logits(xs @ w + b, y) + l2 * (w * w).sum()
        loss.backward()
        return loss

    optimizer.step(closure)
    return Gate(list(names), mean.tolist(), std.tolist(), w.detach().tolist(), b.item())


def fold_of(group: str, folds: int) -> int:
    return zlib.crc32(group.encode()) % folds


def cross_val_predict(
    x: np.ndarray, wrong: np.ndarray, names: list[str], groups: list[str], folds: int = 5, l2: float = 0.01
) -> np.ndarray:
    """Out-of-fold P(wrong); folds hold out whole groups (episodes)."""
    fold = np.array([fold_of(g, folds) for g in groups])
    out = np.zeros(len(x))
    for k in range(folds):
        test = fold == k
        if test.any():
            out[test] = fit_gate(x[~test], wrong[~test], names, l2).p_wrong_matrix(x[test])
    return out
