"""Scripted baseline policies."""

import random

from ddcu.types import Action, ActionType, Decision, Observation


class RandomPolicy:
    """Clicks a uniformly random candidate: a lower bound and a protocol smoke test."""

    def __init__(self, seed: int = 0):
        self._rng = random.Random(seed)

    def reset(self) -> None:
        pass

    def act(self, obs: Observation) -> Decision:
        if not obs.candidates:
            return Decision(action=Action(ActionType.DONE), confidence=1.0, path="decide")
        choice = self._rng.randrange(len(obs.candidates))
        return Decision(
            action=Action(ActionType.CLICK, candidate=choice),
            confidence=1.0 / len(obs.candidates),
            path="decide",
        )
