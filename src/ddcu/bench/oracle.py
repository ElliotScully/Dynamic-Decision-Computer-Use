"""Hand-written solver: plays a flow's `oracle` steps as ordinary `Action`s.

Each step locates a candidate by CSS selector (and optional text / nth) with `WebEnv.locate`,
so a solver proves the flow is solvable through the same observations and actions the model
gets. If a step's target is not on screen the solver is stuck (`StepFailed`): on a clean app
that is a flow bug, on a bugged app it is evidence of a UI bug (a missing or hidden control).
"""

from __future__ import annotations

from ddcu.env.web_env import WebEnv
from ddcu.types import Action, ActionType, Decision, Observation


class StepFailed(Exception):
    """The next oracle step's target is not among the candidates."""


class OraclePolicy:
    def __init__(self, env: WebEnv, steps: list[dict]):
        self._env, self._steps, self._next = env, steps, 0

    def reset(self) -> None:
        self._next = 0

    def act(self, obs: Observation) -> Decision:
        if self._next >= len(self._steps):
            return Decision(Action(ActionType.DONE), confidence=1.0, path="decide")
        step = self._steps[self._next]
        self._next += 1
        return Decision(self._action(step), confidence=1.0, path="decide")

    def _candidate(self, selector: str, step: dict) -> int:
        index = self._env.locate(selector, step.get("text", ""), step.get("nth", 0))
        if index is None:
            raise StepFailed(f"no candidate for {selector!r} text={step.get('text', '')!r}")
        return index

    def _action(self, step: dict) -> Action:
        if "key" in step:
            return Action(ActionType.PRESS_KEY, text=step["key"])
        if "click" in step:
            return Action(ActionType.CLICK, candidate=self._candidate(step["click"], step))
        if "type" in step:
            return Action(ActionType.TYPE, candidate=self._candidate(step["type"], {**step, "text": ""}),
                          text=step["text"])
        if "scroll" in step:
            return Action(ActionType.SCROLL, candidate=self._candidate(step["scroll"], step),
                          text=step.get("direction", "down"))
        if "drag" in step:
            return Action(ActionType.DRAG, candidate=self._candidate(step["drag"], step),
                          target=self._candidate(step["to"], {"nth": step.get("to_nth", 0)}))
        raise ValueError(f"unknown oracle step {step}")
