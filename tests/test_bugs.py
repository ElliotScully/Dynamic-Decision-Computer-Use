"""Fault injection fires only on its trigger, and the benchmark scores it.

The browser tests need headless Chrome, like test_env_miniwob.py."""

import random

import gymnasium as gym
import pytest

from ddcu.env import bugs
from ddcu.env.miniwob_env import MiniWoBEnv, gym_id
from ddcu.env.transitions import act
from ddcu.eval.bug_verdicts import score
from ddcu.types import Action, ActionType


def _chrome_available() -> bool:
    try:
        gym.make(gym_id("click-test-2")).close()
        return True
    except Exception:
        return False


chrome = pytest.mark.skipif(not _chrome_available(), reason="headless Chrome unavailable")


@pytest.fixture(scope="module")
def env():
    with MiniWoBEnv() as env:
        yield env


def _checkbox_page(env):
    obs = env.reset("click-checkboxes", seed=0)
    bugs.stabilize_page(env)
    boxes = [c for c in obs.candidates if c.role == "input_checkbox"]
    return obs, boxes


def _checked(obs) -> list[bool]:
    return [c.checked for c in obs.candidates if c.role == "input_checkbox"]


def _option(options, family):
    return next(o for o in options if o.family == family)


@chrome
def test_dead_control_swallows_only_its_trigger(env):
    obs, boxes = _checkbox_page(env)
    click = Action(ActionType.CLICK, candidate=boxes[0].index)
    dead = _option(bugs.bug_options(click, obs.candidates, random.Random(0)), "dead_control")
    assert bugs.install(env, dead)

    other = Action(ActionType.CLICK, candidate=boxes[-1].index)
    after, _, _ = act(env, other)
    assert _checked(after)[-1] and not bugs.fired(env)  # clean action stays clean

    after, _, _ = act(env, click)
    assert not _checked(after)[0] and bugs.fired(env)


@chrome
def test_wrong_target_toggles_the_neighbour(env):
    obs, boxes = _checkbox_page(env)
    click = Action(ActionType.CLICK, candidate=boxes[1].index)
    wrong = _option(bugs.bug_options(click, obs.candidates, random.Random(0)), "wrong_target")
    assert bugs.install(env, wrong)
    after, _, _ = act(env, click)
    neighbour = [b.ref for b in boxes].index(wrong.affected_ref)
    checked = _checked(after)
    assert not checked[1] and checked[neighbour]


@chrome
def test_benign_delay_settles_within_deadline_but_late_bug_does_not(env):
    for injection_of, expect_checked in ((bugs.benign_delay, True), (None, False)):
        obs, boxes = _checkbox_page(env)
        click = Action(ActionType.CLICK, candidate=boxes[0].index)
        injection = (injection_of(click, obs.candidates) if injection_of
                     else bugs._stale("late", boxes[0], click))
        assert bugs.install(env, injection)
        after, _, _ = act(env, click)
        assert _checked(after)[0] is expect_checked


@chrome
def test_truncated_typing(env):
    obs = env.reset("enter-password", seed=0)
    field = next(c for c in obs.candidates if c.editable)
    typing = Action(ActionType.TYPE, candidate=field.index, text="secret")
    truncate = bugs.Injection("wrong_value", "truncate", field.ref, "", params={"keep": 3})
    assert bugs.install(env, truncate)
    after, _, _ = act(env, typing)
    assert after.candidates[field.index].text == "sec"


def test_score_counts_per_type_and_false_alarms():
    records = [{"label": label, "hard_negative": hn} for label, hn in [
        ("bug:dead_control", None), ("bug:dead_control", None), ("bug:layout", None),
        ("clean", None), ("clean", "benign_delay"), ("agent_mistake", "lookalike")]]
    predictions = ["bug:dead_control", "clean", "bug:dead_control", "clean", "bug:dead_control", "clean"]
    result = score(records, predictions)
    dead = result["per_type"]["dead_control"]
    assert (dead["precision"], dead["recall"]) == (1 / 3, 1 / 2)
    assert result["any_bug"]["recall"] == 2 / 3
    assert result["false_alarm_rate"]["clean"]["rate"] == 1 / 2
    assert result["false_alarm_rate"]["agent_mistake"]["rate"] == 0
    assert result["false_alarm_rate"]["hard_negative:benign_delay"]["rate"] == 1
