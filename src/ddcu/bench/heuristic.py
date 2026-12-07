"""Naive scripted reference agent: a floor for flow completion on the benchmark.

It types each quoted string from the task into the first empty text field, presses Enter after
typing, then clicks controls whose text shares a word with the task, once each, and stops.
"""

from __future__ import annotations

import re

from ddcu.env.miniwob_env import describe_action
from ddcu.types import Action, ActionType, Decision, Observation

CLICKABLE = frozenset({"button", "a", "input_submit", "input_button", "input_checkbox", "input_radio"})


class HeuristicPolicy:
    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self._typed: set[str] = set()
        self._clicked: set[str] = set()
        self._just_typed = False

    def act(self, obs: Observation) -> Decision:
        return Decision(self._choose(obs), confidence=0.5, path="decide")

    def _choose(self, obs: Observation) -> Action:
        if self._just_typed:
            self._just_typed = False
            return Action(ActionType.PRESS_KEY, text="Enter")
        pending = [t for t in obs.text_options if t not in self._typed]
        fields = [c for c in obs.candidates if c.editable and not c.text]
        if pending and fields:
            self._typed.add(pending[0])
            self._just_typed = True
            return Action(ActionType.TYPE, candidate=fields[0].index, text=pending[0])
        words = set(re.findall(r"[a-z]{3,}", obs.task.lower()))
        for c in obs.candidates:
            action = Action(ActionType.CLICK, candidate=c.index)
            name = describe_action(action, obs.candidates)
            if c.role in CLICKABLE and name not in self._clicked and words & set(re.findall(r"[a-z]{3,}", c.text.lower())):
                self._clicked.add(name)
                return action
        return Action(ActionType.DONE)
