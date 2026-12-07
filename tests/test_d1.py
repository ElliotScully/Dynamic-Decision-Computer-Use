"""d1 Decisions API request/response mapping, with the HTTP call stubbed (CPU, cached tokenizer)."""

import pytest
from PIL import Image

from ddcu.model import d1
from ddcu.teacher.session import load_tokenizer
from ddcu.types import ActionType, Candidate, Observation


@pytest.fixture(scope="module")
def tokenizer():
    return load_tokenizer()


def _obs():
    return Observation(
        task="Click OK.",
        screenshot=Image.new("RGB", (160, 210), "white"),
        candidates=[
            Candidate(index=0, ref=10, role="button", text="Cancel", bbox=(0, 0, 50, 20)),
            Candidate(index=1, ref=11, role="button", text="OK", bbox=(60, 0, 110, 20)),
        ],
    )


def _stub(monkeypatch, answer, cost=1e-5):
    sent = {}

    def fake_post(url, headers, body):
        sent.update(url=url, body=body)
        return {"answers": {d1.QUESTION: answer}, "usage": {"input_tokens": 120, "output_tokens": 0, "cost": cost}}

    monkeypatch.setenv("OPENROUTER_API_KEY", "test")
    monkeypatch.setattr(d1, "_post", fake_post)
    return sent


def test_choice_maps_back_to_action_with_probs_and_cost(monkeypatch, tokenizer):
    sent = _stub(monkeypatch, {"type": "choice", "choice": "B", "confidence": 0.9,
                               "probabilities": {"A": 0.05, "B": 0.93, "C": 0.02}})
    policy = d1.D1Policy(d1.D1Remote("liquid/d1.3-ultra"), tokenizer)
    decision = policy.act(_obs())

    body = sent["body"]
    assert sent["url"] == d1.URL and body["model"] == "liquid/d1.3-ultra"
    assert body["state"][0].startswith("Task: Click OK.") and "Choices:" not in body["state"][0]
    assert body["state"][1]["image_url"]["url"].startswith("data:image/png;base64,")
    assert body["questions"][d1.QUESTION]["criteria"] == {
        "A": "click [0]", "B": "click [1]", "C": "done (task is complete)"}
    assert decision.action.type == ActionType.CLICK and decision.action.candidate == 1
    assert decision.confidence == 0.9 and decision.choice_probs["click [1]"] == 0.93
    assert decision.input_tokens == 120 and policy.remote_cost_usd == 1e-5


def test_refusal_answers_done_and_budget_stops_the_run(monkeypatch, tokenizer):
    _stub(monkeypatch, {"type": "refusal"})
    remote = d1.D1Remote("liquid/d1.3-ultra")
    assert d1.D1Policy(remote, tokenizer).act(_obs()).action.type == ActionType.DONE
    assert remote.refusals == 1

    _stub(monkeypatch, {"type": "choice", "choice": "A"}, cost=0.02)
    with pytest.raises(RuntimeError, match="budget"):
        d1.D1Remote("liquid/d1.3-ultra", budget_usd=0.01).answer(_obs(), [])
