import torch

from ddcu.model import policies
from ddcu.model.decide import Readout
from ddcu.model.prompts import Choice
from ddcu.types import Action, ActionType


class FakeObs:
    def __init__(self, history):
        self.history = history


def test_no_repeat_takes_the_next_choice_after_an_action_that_changed_nothing(monkeypatch):
    click0, click1 = Action(ActionType.CLICK, candidate=0), Action(ActionType.CLICK, candidate=1)
    choices = [Choice("A", click0, "click [0]"), Choice("B", click1, "click [1]")]
    readout = Readout(choices, torch.tensor([0.8, 0.2]), 10, 0)
    monkeypatch.setattr(policies, "decide_readout", lambda backbone, obs: readout)
    policy = policies.NoRepeatPolicy(backbone=None)
    assert policy.act(FakeObs([])).action == click0
    assert policy.act(FakeObs(['click button "Next" -> no change'])).action == click1
    assert policy.act(FakeObs(['click button "Next" -> no change', 'click [1]'])).action == click0
    assert policy.overrides == 1
