"""Run a factory app's JS oracle and turn its answer into a `ddcu.types.Action`.

The oracle is `window.oracle = function () { return {type, el, text, target, step_text, expect}; }`:

- `type`: one of "click", "type", "press_key", "scroll", "drag", "done" (`ActionType` values);
- `el`: the DOM element to act on (null for press_key and done);
- `text`: the text to type, the key name, or the scroll/drag direction;
- `target`: for "drag" only, the element to drop on (instead of a direction in `text`);
- `step_text` (optional): the step as a short instruction, e.g. "open the Settings tab";
- `expect` (optional): what the screen shows once the step is done.

It computes the next action from the live page, so it also works after a wrong action.

The element is matched to an observation candidate by its miniwob ref
(`el.dataset.wob_ref`, set by `core.getDOMInfo` for the current observation). If
`el` itself is not a candidate (a `<button>` that wraps a text `<span>`, a `<label>`
around a checkbox), the single candidate inside it is used; zero or several is an
error. Candidates are the visible leaf elements, so make a clickable thing a leaf
or put its text in exactly one child.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field

from ddcu.env.miniwob_env import MiniWoBEnv
from ddcu.model.prompts import build_choices
from ddcu.types import Action, ActionType, Candidate, Decision, EpisodeResult, Observation

MAX_STEPS = 10
DONE_STEP_TEXT = "the task is complete; stop"
MIN_CANDIDATES = 2

# Refs are only valid for elements that were visible in the latest getDOMInfo call.
_ORACLE_JS = """
var describe = function (el) {
  if (el === null || el === undefined) return null;
  if (!(el instanceof Element)) return {error: 'oracle returned a non-element: ' + String(el)};
  var current = function (e) { return e.dataset.wob_eps === 'e' + WOB_EPISODE_ID; };
  var inner = Array.prototype.filter.call(el.querySelectorAll('*'), current)
      .map(function (e) { return Number(e.dataset.wob_ref); });
  return {own: current(el) ? Number(el.dataset.wob_ref) : null, inner: inner,
          name: el.tagName.toLowerCase() + (el.id ? '#' + el.id : '')
                + (el.className && typeof el.className === 'string' ? '.' + el.className.split(' ')[0] : '')};
};
try {
  if (typeof window.oracle !== 'function') return {error: 'window.oracle is not defined'};
  var r = window.oracle();
  if (!r || typeof r !== 'object') return {error: 'oracle returned ' + String(r)};
  var optional = function (v) { return v === undefined || v === null ? null : v; };
  return {type: r.type, text: optional(r.text), step_text: optional(r.step_text), expect: optional(r.expect),
          el: describe(r.el), target: describe(r.target)};
} catch (e) {
  return {error: 'oracle threw: ' + e};
}
"""


class OracleError(Exception):
    """The app's oracle is missing, broken, or names something the model cannot act on."""


def _resolve(info: dict | None, candidates: list[Candidate], role: str) -> int:
    if info is None:
        raise OracleError(f"oracle gave no {role} element")
    if "error" in info:
        raise OracleError(info["error"])
    by_ref = {c.ref: c.index for c in candidates}
    if info["own"] in by_ref:
        return by_ref[info["own"]]
    inside = [by_ref[ref] for ref in info["inner"] if ref in by_ref]
    if len(inside) == 1:
        return inside[0]
    reason = "has several candidates inside it" if inside else "is not a candidate (hidden, off screen, or text-less)"
    raise OracleError(f"oracle {role} <{info['name']}> {reason}")


@dataclass(frozen=True)
class OracleStep:
    action: Action
    step_text: str | None = None  # short instruction for this step
    expect: str | None = None  # what the screen shows afterwards


def oracle_step(env: MiniWoBEnv, obs: Observation) -> OracleStep:
    """The oracle's next step for the live page, as an Action on `obs`'s candidates.

    Raises OracleError if it cannot be mapped. Whether the model is offered
    this action (`build_choices`) is checked by the caller.
    """
    answer = env.execute_script(_ORACLE_JS)
    if "error" in answer:
        raise OracleError(answer["error"])
    for key in ("step_text", "expect"):
        if answer[key] is not None and not (isinstance(answer[key], str) and answer[key].strip()):
            raise OracleError(f"oracle {key} must be a non-empty string, got {answer[key]!r}")
    try:
        kind = ActionType(answer["type"])
    except ValueError:
        raise OracleError(f"oracle type {answer['type']!r} is not one of {[t.value for t in ActionType]}") from None
    return OracleStep(_oracle_action(kind, answer, obs), answer["step_text"], answer["expect"])


def _oracle_action(kind: ActionType, answer: dict, obs: Observation) -> Action:
    text = answer["text"]
    if kind in (ActionType.DONE, ActionType.PRESS_KEY):
        return Action(kind, text=text if kind == ActionType.PRESS_KEY else None)
    index = _resolve(answer["el"], obs.candidates, "el")
    if kind == ActionType.CLICK:
        return Action(kind, candidate=index)
    if kind in (ActionType.TYPE, ActionType.SCROLL):
        return Action(kind, candidate=index, text=text)
    if answer["target"] is not None:  # DRAG onto an element
        return Action(kind, candidate=index, target=_resolve(answer["target"], obs.candidates, "target"))
    return Action(kind, candidate=index, text=text)


@dataclass
class OracleRun:
    """One oracle episode. `errors` is empty when every step was a valid, offered action."""

    result: EpisodeResult
    steps: list[tuple[Observation, Decision]] = field(default_factory=list)
    hints: list[OracleStep] = field(default_factory=list)  # parallel to `steps`
    # The success screen with the DONE step taken on it, when the page reported a positive reward.
    done_step: tuple[Observation, OracleStep] | None = None
    errors: list[str] = field(default_factory=list)
    console_errors: list[str] = field(default_factory=list)
    # Random actions taken first (see `run_oracle`), and whether one of them ended the episode.
    perturbation: list[Action] = field(default_factory=list)
    ended_by_perturbation: bool = False

    def recorded(self) -> tuple[list[tuple[Observation, Decision]], list[OracleStep]]:
        """What to train on: `steps` and `hints`, plus the final DONE step when there is one."""
        if self.done_step is None:
            return self.steps, self.hints
        obs, hint = self.done_step
        return self.steps + [(obs, Decision(action=hint.action, confidence=1.0, path="decide"))], self.hints + [hint]

    @property
    def utterance(self) -> str:
        return self.steps[0][0].task if self.steps else ""

    @property
    def min_candidates(self) -> int:
        return min((len(obs.candidates) for obs, _ in self.steps), default=0)


def run_oracle(env: MiniWoBEnv, task: str, seed: int, tokenizer, max_steps: int = MAX_STEPS,
               perturb: random.Random | None = None, perturb_at: int = 0) -> OracleRun:
    """Play the oracle on `task` and `seed`, stopping at the first step it cannot map to an offered action.

    With `perturb`, 1-2 random offered actions (never DONE) are taken after `perturb_at` oracle
    steps (first, by default) and are not recorded; the oracle then has to finish from whatever
    state they left. If one of them ends the episode, `ended_by_perturbation` is set and the
    reward is its reward.

    The page's end is deferred (`MiniWoBEnv.reset(defer_end=True)`): when an action makes it
    report a positive reward, the run takes one more observation of that success screen, keeps
    it as `done_step` (a DONE action, like the model should emit) and only then ends the episode
    with the reward. `steps` holds the oracle's own actions only.
    """
    obs = env.reset(task, seed, defer_end=True)
    steps: list[tuple[Observation, Decision]] = []
    hints: list[OracleStep] = []
    errors: list[str] = []
    random_actions: list[Action] = []
    done_step = None
    reward, terminated = 0.0, False
    perturbed_by = None  # the step count at which the random actions ended the episode
    for _ in range(max_steps):
        if perturb is not None and len(steps) == perturb_at and not random_actions:
            for _ in range(perturb.randint(1, 2)):
                choices = [c.action for c in build_choices(obs, tokenizer) if c.action.type != ActionType.DONE]
                random_actions.append(perturb.choice(choices))
                obs, reward, terminated, _, _ = env.step(random_actions[-1])
                if env.pending_reward() is not None:
                    obs, reward, terminated = env.finish_episode()
                if terminated:
                    perturbed_by = len(steps)
                    break
            if terminated:
                break
        try:
            step = oracle_step(env, obs)
            offered = {c.action for c in build_choices(obs, tokenizer)}
        except (OracleError, ValueError) as e:  # ValueError: more choices than labels
            errors.append(f"step {obs.step}: {e}")
            break
        action = step.action
        if action not in offered:
            errors.append(f"step {obs.step}: {action} is not among the choices offered for this screen "
                          f"(candidates: {[(c.index, c.role, c.text[:20]) for c in obs.candidates]}, "
                          f"text options: {obs.text_options})")
            break
        steps.append((obs, Decision(action=action, confidence=1.0, path="decide")))
        hints.append(step)
        obs, reward, terminated, _, _ = env.step(action)
        if (pending := env.pending_reward()) is not None:
            if pending > 0 and action.type != ActionType.DONE:
                obs, _, _ = env.observe()  # the settled success screen
                done_step = (obs, OracleStep(Action(ActionType.DONE), DONE_STEP_TEXT))
            obs, reward, terminated = env.finish_episode()
        if terminated or action.type == ActionType.DONE:
            break
    result = EpisodeResult(task_name=task, seed=seed, reward=reward, success=terminated and reward >= 1.0,
                           decisions=[d for _, d in steps])
    return OracleRun(result, steps, hints, done_step, errors, env.browser_errors(), random_actions,
                     ended_by_perturbation=perturbed_by is not None)
