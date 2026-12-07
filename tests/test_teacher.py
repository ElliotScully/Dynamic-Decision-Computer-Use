"""Teacher sessions and export (need headless Chrome and the cached Qwen tokenizer)."""

import json

import gymnasium as gym
import numpy as np
import pytest

from ddcu.env.miniwob_env import MiniWoBEnv, gym_id
from ddcu.env.storage import observation_to_dict
from ddcu.model.prompts import ANSWER_PREFIX
from ddcu.teacher import export, session
from ddcu.types import Action, ActionType


def _chrome_available() -> bool:
    try:
        gym.make(gym_id("click-test-2")).close()
        return True
    except Exception:
        return False


pytestmark = pytest.mark.skipif(not _chrome_available(), reason="headless Chrome unavailable")


@pytest.fixture(scope="module")
def tokenizer():
    return session.load_tokenizer()


@pytest.fixture(scope="module")
def env():
    with MiniWoBEnv() as env:
        yield env


def _rollout(task, seed, actions):
    """Fresh browser each time, like separate CLI commands."""
    with MiniWoBEnv() as env:
        obs = env.reset(task, seed)
        frames = [obs]
        for action in actions:
            obs, *_ = env.step(action)
            frames.append(obs)
    return [(observation_to_dict(o), np.asarray(o.screenshot)) for o in frames]


@pytest.mark.parametrize("task, actions", [
    ("click-checkboxes", [Action(ActionType.CLICK, candidate=0), Action(ActionType.CLICK, candidate=2)]),
    ("enter-text", [Action(ActionType.TYPE, candidate=0, text="hello")]),
    # The scrollable feed is the last candidate: [23] at first, [36] after one scroll.
    ("social-media", [Action(ActionType.SCROLL, candidate=23, text="down"),
                      Action(ActionType.SCROLL, candidate=36, text="down")]),
])
def test_replay_reproduces_screens_and_candidates(task, actions):
    first, second = _rollout(task, 7, actions), _rollout(task, 7, actions)
    for (summary_a, pixels_a), (summary_b, pixels_b) in zip(first, second, strict=True):
        assert summary_a == summary_b
        assert np.array_equal(pixels_a, pixels_b)


def _correct_login_label(current: dict) -> str:
    """Username into the text field, then password into the password field, then Login."""
    obs = current["observation"]
    username, password = obs["text_options"]
    by_role = {c["role"]: c["index"] for c in obs["candidates"]}
    text_field, password_field = by_role["input_text"], by_role["input_password"]
    if obs["candidates"][text_field]["text"] != username:
        wanted = f'type "{username}" into [{text_field}]'
    elif obs["candidates"][password_field]["text"] != password:
        wanted = f'type "{password}" into [{password_field}]'
    else:
        wanted = f"click [{by_role['button']}]"
    return next(c["label"] for c in current["choices"] if c["description"] == wanted)


def test_scripted_login_session_succeeds_and_exports(env, tokenizer, tmp_path):
    session_dir = tmp_path / "login-user_4"
    episode = session.start(env, tokenizer, "login-user", 4, session_dir)
    assert (session_dir / "step_000.png").exists()
    assert "Choices:\nA: click [0]" in (session_dir / "step_000.md").read_text()

    with pytest.raises(ValueError, match="unknown label"):
        session.act(env, tokenizer, session_dir, "ZZZ", "reasoning")

    labels = []
    while not episode["done"]:
        labels.append(_correct_login_label(episode["current"]))
        # A trailing Answer line is accepted and stripped.
        reasoning = f"Step {len(labels)} reasoning.\n{ANSWER_PREFIX} {labels[-1]}"
        episode = session.act(env, tokenizer, session_dir, labels[-1], reasoning)

    assert episode["success"] and episode["end_reason"] == "terminated"
    assert len(episode["steps"]) == 3

    records = export.collect(tmp_path)
    assert [(r["step"], r["label"]) for r in records] == list(enumerate(labels))
    assert all(r["success"] and r["task"] == "login-user" for r in records)
    assert records[0]["reasoning"] == "Step 1 reasoning."

    reason = export.reason_sft_messages(records[0], tokenizer)
    assert reason[-1]["content"][0]["text"] == f"Step 1 reasoning.\n{ANSWER_PREFIX} {labels[0]}"
    decide = export.decide_sft_messages(records[0], tokenizer)
    assert [m["role"] for m in decide] == ["user", "assistant"]
    assert decide[-1]["content"][0]["text"] == f"{ANSWER_PREFIX} {labels[0]}"


def test_replay_mismatch_is_detected(env, tokenizer, tmp_path):
    session_dir = tmp_path / "enter-text_2"
    session.start(env, tokenizer, "enter-text", 2, session_dir)
    session.act(env, tokenizer, session_dir, "A", "Click the text field [0] first.")

    path = session_dir / session.EPISODE_FILE
    episode = json.loads(path.read_text())
    episode["steps"][0]["observation"]["task"] = "something else"
    path.write_text(json.dumps(episode))
    with pytest.raises(session.ReplayError, match="step 0"):
        session.act(env, tokenizer, session_dir, "A", "Click again.")


def test_failed_episode_is_not_exported(env, tokenizer, tmp_path):
    session_dir = tmp_path / "click-test-2_1"
    session.start(env, tokenizer, "click-test-2", 1, session_dir)
    done_label = session.load_episode(session_dir)["current"]["choices"][-1]["label"]
    episode = session.act(env, tokenizer, session_dir, done_label, "Nothing to do.")
    assert episode["done"] and not episode["success"]
    assert export.collect(tmp_path) == []
    assert len(export.collect(tmp_path, only_success=False)) == 1


def test_steps_that_change_nothing_are_not_exported(env, tokenizer, tmp_path):
    # In this inbox, [15] is Briny's trash icon and clicking it changes nothing;
    # [16] is the star that solves the task.
    session_dir = tmp_path / "email-inbox-noscroll_20"
    session.start(env, tokenizer, "email-inbox-noscroll", 20, session_dir)
    session.act(env, tokenizer, session_dir, "P", "Click [15].")
    episode = session.act(env, tokenizer, session_dir, "Q", "Click the star [16].")
    assert episode["success"] and len(episode["steps"]) == 2
    assert [r["step"] for r in export.collect(tmp_path)] == [1]


def _label(current: dict, description: str) -> str:
    return next(c["label"] for c in current["choices"] if c["description"] == description)


def _play(env, tokenizer, session_dir, task, seed, pick_description, max_steps=8):
    episode = session.start(env, tokenizer, task, seed, session_dir)
    while not episode["done"] and len(episode["steps"]) < max_steps:
        description = pick_description(episode["current"]["observation"])
        label = _label(episode["current"], description)
        episode = session.act(env, tokenizer, session_dir, label, f"Choose {description}.")
    return episode


def test_enter_text_2_offers_case_changed_text_and_succeeds(env, tokenizer, tmp_path):
    # Seed 0: 'Type "agustina" in all upper case letters ...'
    def pick(obs):
        assert "AGUSTINA" in obs["text_options"]
        by_role = {c["role"]: c for c in obs["candidates"]}
        if by_role["input_text"]["text"] != "AGUSTINA":
            return f'type "AGUSTINA" into [{by_role["input_text"]["index"]}]'
        return f"click [{by_role['button']['index']}]"

    episode = _play(env, tokenizer, tmp_path / "s", "enter-text-2", 0, pick)
    assert episode["success"]


def test_social_media_scrolls_to_offscreen_user_and_succeeds(env, tokenizer, tmp_path):
    # Seed 2: 'For the user @leo, click on the "Share via DM" button.'; @leo starts below the feed.
    first = env.reset("social-media", 2)
    assert not any(c.text == "@leo" for c in first.candidates)
    assert [c.hint for c in first.candidates if c.scrollable] == ["area"]

    def pick(obs):
        cands = obs["candidates"]
        share = [c for c in cands if c["text"] == "Share via DM"]
        if share:
            return f"click [{share[0]['index']}]"
        user = next((c["index"] for c in cands if c["text"] == "@leo"), None)
        more = [c["index"] for c in cands if c["hint"] == "more" and user is not None and c["index"] > user]
        if more:
            return f"click [{more[0]}]"
        feed = next(c["index"] for c in cands if c.get("scrollable"))
        return f"scroll down [{feed}]"

    episode = _play(env, tokenizer, tmp_path / "s", "social-media", 2, pick)
    assert episode["success"]
    actions = [step["action"]["type"] for step in episode["steps"]]
    assert "scroll" in actions
    assert episode["steps"][-1]["observation"]["history"][0] == 'scroll down div "" (area)'


class FakeTeacher:
    """Answers with a fixed choice description, e.g. the `done` choice."""

    model, name = "gpt-6.2-sol", "fake"

    def __init__(self, pick):
        self.pick = pick

    def ask(self, prompt, png):
        from ddcu.teacher.api import TeacherReply

        label = self.pick(prompt)
        text = "The page shows the form.\nAnswer: " + label if label else "I am not sure."
        return TeacherReply(text, input_tokens=1000, output_tokens=500, reasoning_tokens=400, latency_s=0.1)


def _label_for(prompt, description_start):
    for line in prompt.splitlines():
        label, _, desc = line.partition(": ")
        if desc.startswith(description_start) and len(label) <= 2 and label.isupper():
            return label
    return None


def test_api_driver_plays_episode_and_logs_cost(env, tokenizer, tmp_path):
    from ddcu.teacher.driver import play_episode

    teacher = FakeTeacher(lambda prompt: _label_for(prompt, "done"))
    summary = play_episode(env, tokenizer, teacher, "click-button", 1, tmp_path / "s")
    assert summary["done"] and summary["error"] is None
    assert summary["steps"] == 1 and summary["calls"] == 1
    assert summary["cost_usd"] == pytest.approx((1000 * 2 + 500 * 10) / 1e6)


def test_api_driver_stops_on_unparseable_answers(env, tokenizer, tmp_path):
    from ddcu.teacher.driver import ATTEMPTS_PER_STEP, play_episode

    summary = play_episode(env, tokenizer, FakeTeacher(lambda prompt: None), "click-button", 1, tmp_path / "s")
    assert not summary["done"] and "no valid answer" in summary["error"]
    assert summary["calls"] == ATTEMPTS_PER_STEP
