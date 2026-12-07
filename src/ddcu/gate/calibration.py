"""Temperature scaling of the decide label logits (SPEC §3.3, §6.4).

One scalar T divides the logits before the softmax; it is fitted by minimising the
NLL of the gold choice on held-out states. Rows carry variable-length logits, so
they are padded into one matrix and the padding is masked out.
"""

from __future__ import annotations

import json
from pathlib import Path

import torch

from ddcu.eval.metrics import expected_calibration_error


def _padded(logits: list[list[float]]) -> tuple[torch.Tensor, torch.Tensor]:
    """Zero-padded logits and a mask of the real entries."""
    width = max(len(z) for z in logits)
    out = torch.zeros(len(logits), width)
    mask = torch.zeros(len(logits), width, dtype=torch.bool)
    for i, z in enumerate(logits):
        out[i, : len(z)] = torch.tensor(z)
        mask[i, : len(z)] = True
    return out, mask


def _scaled(z: torch.Tensor, mask: torch.Tensor, temperature) -> torch.Tensor:
    # Mask after dividing, so padding gets zero probability and no gradient.
    return (z / temperature).masked_fill(~mask, float("-inf"))


def nll(logits: list[list[float]], gold: list[int], temperature: float = 1.0) -> float:
    z, mask = _padded(logits)
    return float(torch.nn.functional.cross_entropy(_scaled(z, mask, temperature), torch.tensor(gold)))


def fit_temperature(logits: list[list[float]], gold: list[int], steps: int = 100) -> float:
    """T > 0 minimising the mean gold-choice NLL (optimised as log T with LBFGS)."""
    (z, mask), y = _padded(logits), torch.tensor(gold)
    log_t = torch.zeros((), requires_grad=True)
    optimizer = torch.optim.LBFGS([log_t], lr=0.1, max_iter=steps, line_search_fn="strong_wolfe")

    def closure():
        optimizer.zero_grad()
        loss = torch.nn.functional.cross_entropy(_scaled(z, mask, log_t.exp()), y)
        loss.backward()
        return loss

    optimizer.step(closure)
    return log_t.exp().item()


def max_probs(logits: list[list[float]], temperature: float = 1.0) -> list[float]:
    z, mask = _padded(logits)
    return _scaled(z, mask, temperature).softmax(-1).max(-1).values.tolist()


def calibration_report(logits: list[list[float]], gold: list[int], temperature: float = 1.0) -> dict:
    """NLL, ECE, mean confidence and accuracy of the argmax at a given temperature."""
    confs = max_probs(logits, temperature)
    correct = [max(range(len(z)), key=z.__getitem__) == g for z, g in zip(logits, gold)]
    return {
        "temperature": temperature,
        "nll": nll(logits, gold, temperature),
        "ece": expected_calibration_error(confs, correct),
        "mean_confidence": sum(confs) / len(confs),
        "accuracy": sum(correct) / len(correct),
    }


def save_temperature(temperature: float, path: Path, **info) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps({"temperature": temperature, **info}, indent=2))


def load_temperature(path: Path) -> float:
    return float(json.loads(Path(path).read_text())["temperature"])
