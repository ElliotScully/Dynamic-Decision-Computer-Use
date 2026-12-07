"""Integration tests for the MiniWoB wrapper and rollout loop (need headless Chrome)."""

import json

import gymnasium as gym
import pytest

from ddcu.env.miniwob_env import MiniWoBEnv, gym_id
from ddcu.eval.rollout import run_episode, summarize, write_results_jsonl
from ddcu.eval.scripted import RandomPolicy
from ddcu.types import Action, ActionType


def _chrome_available() -> bool:
    # selenium-manager downloads Chrome on first use; skip if that fails.
    # Only miniwob's own env is launched, so bugs in our wrapper still fail.
    try:
        gym.make(gym_id("click-test-2")).close()
        return True
    except Exception:
        return False


pytestmark = pytest.mark.skipif(not _chrome_available(), reason="headless Chrome unavailable")


@pytest.fixture(scope="module")
def env():
    with MiniWoBEnv() as env:
        yield env


@pytest.mark.parametrize("task", ["click-button", "login-user", "click-checkboxes"])
def test_reset_gives_candidates_inside_screenshot(env, task):
    obs = env.reset(task, seed=0)
    width, height = obs.screenshot.size
    assert obs.task
    assert obs.candidates
    assert [c.index for c in obs.candidates] == list(range(len(obs.candidates)))
    for c in obs.candidates:
        x0, y0, x1, y1 = c.bbox
        assert 0 <= x0 < x1 <= width and 0 <= y0 < y1 <= height


def test_bboxes_match_screenshot_pixels(env):
    # The login button is drawn with a dark border; it should sit on the bbox edge.
    obs = env.reset("login-user", seed=0)
    button = next(c for c in obs.candidates if c.role == "button")
    x0, y0, x1, y1 = (round(v) for v in button.bbox)
    gray = obs.screenshot.convert("L")
    inside = gray.getpixel(((x0 + x1) // 2, (y0 + y1) // 2 - 6))
    assert gray.getpixel(((x0 + x1) // 2, y1 - 1)) < inside - 40  # bottom border
    assert gray.getpixel(((x0 + x1) // 2, y1 + 3)) > inside  # white page below


def test_login_with_type_and_click_succeeds(env):
    obs = env.reset("login-user", seed=1)
    username, password = obs.text_options
    by_role = {c.role: c.index for c in obs.candidates}

    obs, *_ = env.step(Action(ActionType.TYPE, candidate=by_role["input_text"], text=username))
    assert any(c.role == "input_text" and c.text == username for c in obs.candidates)
    env.step(Action(ActionType.TYPE, candidate=by_role["input_password"], text=password))
    button = next(c for c in obs.candidates if c.role == "button")
    x0, y0, x1, y1 = button.bbox
    _, reward, terminated, _, _ = env.step(
        Action(ActionType.CLICK, point=((x0 + x1) / 2, (y0 + y1) / 2))
    )
    assert terminated and reward == 1.0


def test_random_policy_episode(env, tmp_path):
    result = run_episode(env, RandomPolicy(seed=0), "click-button", seed=0, max_steps=5)
    assert 1 <= len(result.decisions) <= 5
    assert all(d.path == "decide" for d in result.decisions)
    summary = summarize([result])
    assert summary["episodes"] == 1
    assert summary["decide_fraction"] == 1.0

    path = tmp_path / "results.jsonl"
    write_results_jsonl([result], path)
    record = json.loads(path.read_text())
    assert record["task_name"] == "click-button"
    assert record["decisions"][0]["action"]["type"] == "click"
