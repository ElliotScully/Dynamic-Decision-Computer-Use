"""Baseline policies over the decide and reason paths (SPEC §6)."""

from __future__ import annotations

import time
from dataclasses import replace

from ddcu.gate.completion import head_input
from ddcu.gate.features import state_features
from ddcu.gate.model import Gate
from ddcu.model.backbone import Backbone
from ddcu.model.decide import decide, decide_readout, decide_with_readout, loop_readout, readout_decision
from ddcu.model.loop import LoopWorkspace
from ddcu.env.history import NO_CHANGE
from ddcu.model.reason import reason
from ddcu.types import Action, ActionType, Decision, Observation


class AlwaysDecidePolicy:
    def __init__(self, backbone: Backbone):
        self.backbone = backbone

    def reset(self) -> None:
        pass

    def act(self, obs: Observation) -> Decision:
        return decide(self.backbone, obs)


class NoRepeatPolicy:
    """Decide, but never repeat an action that just changed nothing: take the next-best choice.

    The history marks an action whose element list did not change with "-> no change"; repeating
    it is the usual stuck loop. Copy keys are exempt (they change nothing visible by design).
    """

    EXEMPT = {"Ctrl+C", "Ctrl+A"}

    def __init__(self, backbone: Backbone):
        self.backbone = backbone
        self.last: Action | None = None
        self.overrides = 0

    def reset(self) -> None:
        self.last = None

    def act(self, obs: Observation) -> Decision:
        start = time.perf_counter()
        readout = decide_readout(self.backbone, obs)
        stuck = self.last is not None and obs.history and NO_CHANGE in obs.history[-1]
        if stuck and self.last.text not in self.EXEMPT:
            blocked = [c.action == self.last for c in readout.choices]
            if any(blocked) and not all(blocked) and readout.choices[int(readout.probs.argmax())].action == self.last:
                probs = readout.probs.clone()
                probs[[i for i, b in enumerate(blocked) if b]] = 0
                readout = replace(readout, probs=probs / probs.sum())
                self.overrides += 1
        decision = readout_decision(readout, time.perf_counter() - start)
        self.last = decision.action
        return decision


class LoopPolicy:
    """Decide through the looped workspace: `iterations` iterations, or fewer with stability halting.

    `iterations_used` keeps the count of every step, for the run's mean K.
    """

    def __init__(self, backbone: Backbone, workspace: LoopWorkspace, iterations: int, halt: bool = False):
        self.backbone = backbone
        self.workspace = workspace
        self.iterations = iterations
        self.halt = halt
        self.iterations_used: list[int] = []

    def reset(self) -> None:
        pass

    def readout(self, obs: Observation):
        readout, used = loop_readout(self.backbone, self.workspace, obs, self.iterations, self.halt)
        self.iterations_used.append(used)
        return readout, used

    def act(self, obs: Observation) -> Decision:
        start = time.perf_counter()
        readout, _ = self.readout(obs)
        return readout_decision(readout, time.perf_counter() - start)


class AlwaysReasonPolicy:
    def __init__(self, backbone: Backbone, max_new_tokens: int = 256):
        self.backbone = backbone
        self.max_new_tokens = max_new_tokens

    def reset(self) -> None:
        pass

    def act(self, obs: Observation) -> Decision:
        return reason(self.backbone, obs, self.max_new_tokens)


class ThresholdCascadePolicy:
    """Decide first; escalate to reasoning when confidence < threshold."""

    def __init__(self, backbone: Backbone, threshold: float, max_new_tokens: int = 256):
        self.backbone = backbone
        self.threshold = threshold
        self.max_new_tokens = max_new_tokens

    def reset(self) -> None:
        pass

    def act(self, obs: Observation) -> Decision:
        fast = decide(self.backbone, obs)
        if fast.confidence >= self.threshold:
            return fast
        return escalate(self.backbone, obs, fast, self.max_new_tokens)


class GatePolicy:
    """Decide first; escalate to reasoning when the learned gate predicts the
    decide answer is wrong (ddcu.gate.model.Gate, features from ddcu.gate.features)."""

    def __init__(self, backbone: Backbone, gate: Gate, max_new_tokens: int = 256):
        self.backbone = backbone
        self.gate = gate
        self.max_new_tokens = max_new_tokens

    def reset(self) -> None:
        pass

    def act(self, obs: Observation) -> Decision:
        fast, readout = decide_with_readout(self.backbone, obs)
        if not self.gate.escalate(state_features(readout.logits, readout.choices, obs)):
            return fast
        return escalate(self.backbone, obs, fast, self.max_new_tokens)


class CompletionPolicy:
    """Stop by the task-complete head (ddcu.gate.completion): DONE when P(complete) >= its
    threshold, otherwise the decide path's best non-DONE choice."""

    def __init__(self, backbone: Backbone, head: Gate):
        self.backbone = backbone
        self.head = head

    def reset(self) -> None:
        pass

    def act(self, obs: Observation) -> Decision:
        start = time.perf_counter()
        readout = decide_readout(self.backbone, obs, with_hidden=True)
        probs = readout.probs.tolist()
        is_done = [c.action.type == ActionType.DONE for c in readout.choices]
        p_done = sum(p for p, d in zip(probs, is_done) if d)
        x = head_input(readout.hidden.numpy(), state_features(readout.logits, readout.choices, obs), p_done)
        p_complete = float(self.head.p_wrong_matrix(x[None])[0])
        if p_complete >= self.head.threshold:
            action, confidence = Action(ActionType.DONE), p_complete
        else:
            best = max((i for i, d in enumerate(is_done) if not d), key=probs.__getitem__)
            action, confidence = readout.choices[best].action, probs[best]
        return Decision(
            action=action,
            confidence=confidence,
            path="decide",
            input_tokens=readout.input_tokens,
            visual_tokens=readout.visual_tokens,
            latency_s=time.perf_counter() - start,
            choice_probs={**readout.as_dict(), "p_complete": p_complete},
        )


class RouterPolicy:
    """Decide first; reason when the S5 router (ddcu.rl.router) gives p(reason) >= 0.5.

    Greedy at every level: the router's choice, the decide argmax, greedy CoT.
    """

    def __init__(self, backbone: Backbone, router, max_new_tokens: int = 256):
        self.backbone = backbone
        self.router = router
        self.max_new_tokens = max_new_tokens

    def reset(self) -> None:
        pass

    def act(self, obs: Observation) -> Decision:
        start = time.perf_counter()
        readout = decide_readout(self.backbone, obs, with_hidden=True)
        choice, prob = readout.best
        fast = Decision(
            action=choice.action,
            confidence=prob,
            path="decide",
            input_tokens=readout.input_tokens,
            visual_tokens=readout.visual_tokens,
            latency_s=time.perf_counter() - start,
            choice_probs=readout.as_dict(),
        )
        if self.router.reason_prob(readout, obs) < 0.5:
            return fast
        return escalate(self.backbone, obs, fast, self.max_new_tokens)


def escalate(backbone: Backbone, obs: Observation, fast: Decision, max_new_tokens: int) -> Decision:
    """Run the reason path after `fast`; the escalated step pays for both passes."""
    slow = reason(backbone, obs, max_new_tokens)
    return replace(
        slow,
        input_tokens=fast.input_tokens + slow.input_tokens,
        latency_s=fast.latency_s + slow.latency_s,
        escalated=True,
    )
