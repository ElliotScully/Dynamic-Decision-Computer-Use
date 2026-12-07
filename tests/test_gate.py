"""S4 calibration, gate and GatePolicy (CPU, synthetic data and stubs)."""

import numpy as np
import pytest
import torch
from PIL import Image

from ddcu.gate import calibration, routing
from ddcu.gate.features import FEATURE_NAMES
from ddcu.gate.model import Gate, cross_val_predict, fit_gate
from ddcu.model import policies
from ddcu.model.decide import Readout
from ddcu.model.prompts import Choice
from ddcu.types import Action, ActionType, Decision, Observation


def test_temperature_scaling_fixes_overconfident_logits():
    gen = torch.Generator().manual_seed(0)
    true_logits = torch.randn(400, 4, generator=gen)
    gold = torch.multinomial(true_logits.softmax(-1), 1, generator=gen).squeeze(1).tolist()
    logits = (4 * true_logits).tolist()  # same ranking, far too sharp
    logits = [z[:3] if i % 2 else z for i, z in enumerate(logits)]  # mixed choice counts
    gold = [min(g, len(z) - 1) for g, z in zip(gold, logits)]
    t = calibration.fit_temperature(logits, gold)
    before = calibration.calibration_report(logits, gold)
    after = calibration.calibration_report(logits, gold, t)
    assert 3 < t < 5.5
    assert after["nll"] < before["nll"] - 0.3
    assert after["ece"] < before["ece"]
    assert after["accuracy"] == before["accuracy"]  # temperature never changes the argmax


def test_routing_curve_and_threshold_on_hand_example():
    scores, decide_ok, reason_ok = [0.9, 0.5, 0.1], [False, True, True], [True, False, True]
    curve = routing.routing_curve(scores, decide_ok, reason_ok)
    assert [p["escalated"] for p in curve] == pytest.approx([0, 1 / 3, 2 / 3, 1])
    assert [p["accuracy"] for p in curve] == pytest.approx([2 / 3, 1, 2 / 3, 2 / 3])
    assert routing.accuracy_at_budget(curve, 0.4) == 1.0
    assert routing.pick_threshold(curve, cost=0.05)["threshold"] == 0.9
    assert routing.random_accuracy(0.5, decide_ok, reason_ok) == pytest.approx(2 / 3)
    assert routing.oracle(decide_ok, reason_ok) == {"escalated": pytest.approx(1 / 3), "accuracy": 1.0}


def test_gate_learns_which_steps_are_wrong():
    rng = np.random.default_rng(0)
    n = 300
    x = rng.normal(size=(n, len(FEATURE_NAMES)))
    wrong = rng.random(n) < 1 / (1 + np.exp(4 * x[:, 0] + 2))  # low feature 0 -> likely wrong
    groups = [f"ep{i // 3}" for i in range(n)]
    oof = cross_val_predict(x, wrong, list(FEATURE_NAMES), groups, folds=5)
    assert routing.auroc(oof, wrong) > 0.8
    gate = fit_gate(x, wrong, list(FEATURE_NAMES))
    assert gate.weights[0] < 0 and abs(gate.weights[0]) == max(abs(w) for w in gate.weights)


def _readout(logits):
    choices = [Choice(label, Action(ActionType.CLICK, candidate=i), f"click [{i}]") for i, label in enumerate("AB")]
    z = torch.tensor(logits)
    return Readout(choices, z.softmax(-1), input_tokens=100, visual_tokens=50, logits=z)


def test_gate_policy_escalates_only_when_gate_fires(monkeypatch, tmp_path):
    # Gate that fires when max_prob < 0.8 (weight only on max_prob).
    names = list(FEATURE_NAMES)
    weights = [-50.0 if name == "max_prob" else 0.0 for name in names]
    Gate(names, [0.0] * len(names), [1.0] * len(names), weights, 40.0, threshold=0.5).save(tmp_path / "gate.json")
    gate = Gate.load(tmp_path / "gate.json")

    def fake_decide(backbone, obs):
        readout = backbone  # the stub "backbone" is the readout to return
        choice, p = readout.best
        return Decision(choice.action, p, "decide", input_tokens=100, latency_s=0.1), readout

    def fake_reason(backbone, obs, max_new_tokens):
        return Decision(Action(ActionType.CLICK, candidate=1), 0.7, "reason", tokens_generated=30,
                        input_tokens=120, latency_s=1.0)

    monkeypatch.setattr(policies, "decide_with_readout", fake_decide)
    monkeypatch.setattr(policies, "reason", fake_reason)
    obs = Observation("task", Image.new("RGB", (8, 8)), candidates=[])

    sure = policies.GatePolicy(_readout([6.0, 0.0]), gate).act(obs)
    assert sure.path == "decide" and not sure.escalated and sure.action.candidate == 0

    unsure = policies.GatePolicy(_readout([0.3, 0.0]), gate).act(obs)
    assert unsure.path == "reason" and unsure.escalated and unsure.action.candidate == 1
    assert unsure.input_tokens == 220 and unsure.latency_s == pytest.approx(1.1)
