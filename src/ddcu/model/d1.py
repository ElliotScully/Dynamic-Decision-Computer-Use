"""Liquid AI d1 decision models (OpenRouter Decisions API) as the decide policy.

One request per step: the state is our prompt text (task, history, elements)
plus the screenshot, and a single `choice` question whose criteria map our
choice labels to action descriptions. The API returns the winning label, a
probability per label and a confidence, so no text is generated or parsed.
Evaluation only: d1 outputs must not be used as training data.
"""

from __future__ import annotations

import base64
import io
import os
import time

from ddcu.model import prompts
from ddcu.teacher.api import _post
from ddcu.types import Decision, Observation

URL = "https://openrouter.ai/api/alpha/decisions"
QUESTION = "action"
INSTRUCTIONS = "Pick the choice that best advances the task."


def decision_request(model: str, obs: Observation, choices: list[prompts.Choice]) -> dict:
    png = io.BytesIO()
    obs.screenshot.save(png, format="PNG")
    image = "data:image/png;base64," + base64.b64encode(png.getvalue()).decode()
    return {
        "model": model,
        "state": [prompts.state_text(obs), {"type": "image_url", "image_url": {"url": image}}],
        "questions": {QUESTION: {
            "type": "choice",
            "instructions": INSTRUCTIONS,
            "criteria": {c.label: c.description for c in choices},
        }},
    }


class D1Remote:
    """Decisions API client; `answer` returns None when the model refuses.

    Stops the run (RuntimeError) once the reported spend passes `budget_usd`.
    """

    def __init__(self, model: str = "liquid/d1.3-ultra", budget_usd: float = 5.0):
        self.model, self.budget_usd = model, budget_usd
        self.cost_usd = 0.0
        self.refusals = 0
        self._key = os.environ["OPENROUTER_API_KEY"]

    def _ask(self, body: dict) -> tuple[dict, dict, float]:
        """POST one request; returns (answer to QUESTION, usage, latency) and tracks spend."""
        start = time.perf_counter()
        data = _post(URL, {"Authorization": f"Bearer {self._key}"}, body)
        latency = time.perf_counter() - start
        usage = data.get("usage") or {}
        self.cost_usd += usage.get("cost") or 0.0
        if self.cost_usd > self.budget_usd:
            raise RuntimeError(f"d1 spend ${self.cost_usd:.4f} passed the ${self.budget_usd} budget")
        return data["answers"][QUESTION], usage, latency

    def check(self, obs: Observation, expect: str) -> bool | None:
        """Does the screen show `expect`? None on a refusal."""
        body = decision_request(self.model, obs, [])
        body["questions"][QUESTION] = {
            "type": "choice",
            "instructions": f"Does the screen now show this: {expect}",
            "criteria": {"yes": "the screen shows it", "no": "the screen does not show it"},
        }
        result = self._ask(body)[0]
        if result.get("type") != "choice" or result.get("choice") not in ("yes", "no"):
            self.refusals += 1
            return None
        return result["choice"] == "yes"

    def answer(self, obs: Observation, choices: list[prompts.Choice]) -> Decision | None:
        result, usage, latency = self._ask(decision_request(self.model, obs, choices))
        by_label = {c.label: c for c in choices}
        if result.get("type") != "choice" or result.get("choice") not in by_label:
            self.refusals += 1
            return None
        probs = result.get("probabilities") or {}
        return Decision(
            action=by_label[result["choice"]].action,
            confidence=float(result.get("confidence", probs.get(result["choice"], 0.0))),
            path="decide",
            input_tokens=usage.get("input_tokens", 0),
            latency_s=latency,
            choice_probs={by_label[k].description: float(p) for k, p in probs.items() if k in by_label},
        )


class D1Policy:
    """Every step goes to d1. A refusal answers `done`, which ends the episode."""

    def __init__(self, remote: D1Remote, tokenizer):
        self.remote, self.tokenizer = remote, tokenizer

    @property
    def remote_cost_usd(self) -> float:
        return self.remote.cost_usd

    def reset(self) -> None:
        pass

    def act(self, obs: Observation) -> Decision:
        choices = prompts.build_choices(obs, self.tokenizer)
        decision = self.remote.answer(obs, choices)
        if decision is None:
            return Decision(action=choices[-1].action, confidence=0.0, path="decide")
        return decision
