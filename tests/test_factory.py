"""App factory: loading apps, the oracle -> Action mapping, and the validator (need headless Chrome
and the cached Qwen tokenizer, like the other env tests)."""

import gymnasium as gym
import pytest

from ddcu.env import factory
from ddcu.env.factory import app_meta, is_heldout_app, list_apps, quoted_fields
from ddcu.env.factory_oracle import oracle_step, run_oracle
from ddcu.env.factory_validate import _recovery_problems, near_duplicate_warnings, validate_app
from ddcu.env.miniwob_env import MiniWoBEnv, gym_id
from ddcu.teacher.export import collect, decide_sft_messages
from ddcu.teacher.session import load_tokenizer
from ddcu.train.traces import write_episode
from ddcu.types import Action, ActionType

ORACLE_OK = """
  var word = target;
  if (box.value !== word) return {type: 'type', el: box, text: word};
  return {type: 'click', el: document.getElementById('go')};   // a <button> wrapping one <span>
"""
APP = """<!DOCTYPE html><html><head><script type="application/json" id="ddcu-app">
{"size": "SIZE", "skills": ["click", "type"], "recoverable": false}</script>
<link rel="stylesheet" href="../core/core.css"><script src="../core/core.js"></script>
<style>STYLE</style>
<script src="../core/d3.v3.min.js"></script>
<script>
var target = null, box = null;
var genProblem = function() {
  d3.select('#area').html('');
  target = core.sample(['alpha', 'beta', 'gamma', 'delta']);
  box = d3.select('#area').append('input').attr('type', 'text').node();
  d3.select('#area').append('button').attr('id', 'go').html('<span>Go</span>')
    .on('click', function() {
      core.endEpisode(box.value === target ? 1.0 : -1.0);
      if (box.value === target) d3.select('#area').html('<p>Saved</p>');
    });
  d3.select('#query').html('Type "' + target + '" then click Go ' + MARKER + '.');
};
window.oracle = function() { ORACLE };
window.onload = function() { core.startEpisode(); };
</script></head><body><div id="wrap"><div id="query"></div><div id="area"></div></div></body></html>"""


def _chrome_available() -> bool:
    try:
        gym.make(gym_id("click-test-2")).close()
        return True
    except Exception:
        return False


needs_chrome = pytest.mark.skipif(not _chrome_available(), reason="headless Chrome unavailable")


def test_quoted_values_are_text_options():
    assert quoted_fields('Type "Ada Lovelace" and "x1"') == [("quoted0", "Ada Lovelace"), ("quoted1", "x1")]


def test_split_is_fixed_and_by_family():
    names = [f"app{i}-x" for i in range(400)]
    assert 0.05 < sum(map(is_heldout_app, names)) / len(names) < 0.25
    assert is_heldout_app("checkout-2") == is_heldout_app("checkout")


def test_near_duplicates_of_heldout_tasks_are_flagged():
    assert near_duplicate_warnings("click-button-grid", "Click Button", ["Click the OK button."])
    assert not near_duplicate_warnings("account-settings", "Account settings", ["Turn on Dark mode, then Save."])


def test_shipped_apps_have_valid_metadata():
    assert all(app_meta(name).skills for name in list_apps())


@pytest.fixture
def tmp_apps(tmp_path, monkeypatch):
    """A factory dir holding a tiny app per oracle body; `rand` puts the clock in the utterance."""
    monkeypatch.setenv(factory.APPS_DIR_ENV, str(tmp_path))
    bodies = {
        "ok": ORACLE_OK,
        "hidden": "return {type: 'click', el: document.createElement('div')};",  # not on the page
        "early": "return {type: 'click', el: document.getElementById('go')};",  # Go before typing: reward -1
        "untyped": "return {type: 'type', el: box, text: 'zzz'};",  # not in the utterance's quotes
    }
    for name, body in bodies.items():
        (tmp_path / f"{name}.html").write_text(
            APP.replace("ORACLE", body).replace("MARKER", "''").replace("SIZE", "standard").replace("STYLE", ""))
    (tmp_path / "rand.html").write_text(
        APP.replace("ORACLE", ORACLE_OK).replace("MARKER", "Date.now()").replace("SIZE", "standard").replace("STYLE", ""))
    # desktop size: the task area is 800x600 and the query sits to its right, outside the screenshot
    (tmp_path / "wide.html").write_text(
        APP.replace("ORACLE", ORACLE_OK).replace("MARKER", "''").replace("SIZE", "desktop").replace(
            "STYLE", "#wrap, #sync-task-cover { width: 800px; height: 600px; } #query { position: absolute; left: 810px; }"))
    return tmp_path


@pytest.fixture(scope="module")
def tokenizer():
    return load_tokenizer()


@pytest.fixture(scope="module")
def env():
    with MiniWoBEnv() as env:
        yield env


@needs_chrome
def test_factory_app_loads_at_its_size_and_normal_tasks_still_work(env):
    obs = env.reset("factory/account-settings", seed=0)
    assert obs.screenshot.size == (375, 667)
    assert len(obs.candidates) >= 2 and obs.text_options and obs.task
    assert env.reset("factory/tag-editor", seed=0).screenshot.size == (160, 210)
    assert env.reset("click-button", seed=0).screenshot.size == (160, 210)


@needs_chrome
def test_oracle_actions_map_to_candidates(env, tokenizer, tmp_apps):
    run = run_oracle(env, "factory/ok", seed=1, tokenizer=tokenizer)
    first, second = (decision.action for _, decision in run.steps)
    obs = run.steps[0][0]
    assert run.result.success and not run.errors and not run.console_errors
    assert first == Action(ActionType.TYPE, candidate=first.candidate, text=obs.text_options[0])
    assert obs.candidates[first.candidate].editable
    # the oracle named the <button>; the single candidate inside it is the <span> "Go"
    assert second.type == ActionType.CLICK and obs.candidates[second.candidate].role != "button"


@needs_chrome
@pytest.mark.parametrize("app, message", [
    ("hidden", "not a candidate"),
    ("untyped", "not among the choices"),
])
def test_oracle_mistakes_are_reported(env, tokenizer, tmp_apps, app, message):
    run = run_oracle(env, f"factory/{app}", seed=0, tokenizer=tokenizer)
    assert not run.result.success and message in run.errors[0]


@needs_chrome
def test_validator_passes_good_app_and_flags_unseeded_randomness(env, tokenizer, tmp_apps):
    assert validate_app(env, "ok", [0, 1, 2], tokenizer).passed
    report = validate_app(env, "rand", [0, 1, 2], tokenizer)
    assert any("different first screen" in p for p in report.problems)


@needs_chrome
def test_desktop_size(env, tmp_apps):
    assert env.reset("factory/wide", seed=0).screenshot.size == (800, 600)


@needs_chrome
def test_oracle_clears_text_typed_twice(env, tokenizer):
    """After a wrong action the oracle still finishes: typing appends, so it has to clear the field."""
    obs = env.reset("factory/account-settings", seed=2)
    box = next(c.index for c in obs.candidates if c.editable)
    for _ in range(2):
        obs, *_ = env.step(Action(ActionType.TYPE, candidate=box, text=obs.text_options[0]))
    for _ in range(10):
        step = oracle_step(env, obs)
        obs, reward, terminated, *_ = env.step(step.action)
        if terminated:
            break
    assert terminated and reward == 1.0


@needs_chrome
def test_validator_reports_unrecoverable_oracle(env, tokenizer, tmp_apps):
    # clicking Go early ends the episode with -1 and typing twice breaks the oracle
    problems = _recovery_problems(env, "factory/ok", "ok", list(range(8)), tokenizer)
    assert problems and "not recoverable after random actions" in problems[0]


@needs_chrome
def test_solved_episode_ends_with_a_done_step_on_the_success_screen(env, tokenizer, tmp_apps, tmp_path):
    run = run_oracle(env, "factory/ok", seed=1, tokenizer=tokenizer)
    steps, hints = run.recorded()
    done_obs, done = steps[-1][0], steps[-1][1].action
    assert run.result.success and len(run.steps) == 2 and len(steps) == 3 and len(hints) == 3
    assert done.type == ActionType.DONE and hints[-1].step_text == "the task is complete; stop"
    assert [c.text for c in done_obs.candidates] == ["Saved"]  # the screen after the click, not the form

    episode = write_episode(tmp_path / "ok_1", steps, run.result, tokenizer, max_steps=10)
    record = collect(tmp_path, source="factory")[-1]
    answer = decide_sft_messages(record, tokenizer)[-1]["content"][0]["text"]
    assert episode["success"] and record["action"]["type"] == "done" and answer.endswith(record["label"])
    assert not env.execute_script("return window.ddcuPending;")  # the episode was ended for real


@needs_chrome
def test_failed_episode_has_no_done_step_and_miniwob_is_unaffected(env, tokenizer, tmp_apps):
    run = run_oracle(env, "factory/early", seed=1, tokenizer=tokenizer)
    assert run.done_step is None and run.result.reward == -1.0 and not run.result.success
    assert len(run.recorded()[0]) == len(run.steps) == 1
    with pytest.raises(ValueError, match="only for factory"):
        env.reset("click-button", seed=0, defer_end=True)
    obs = env.reset("click-button", seed=0)
    env.step(Action(ActionType.CLICK, candidate=obs.candidates[0].index))
    assert env.pending_reward() is None
