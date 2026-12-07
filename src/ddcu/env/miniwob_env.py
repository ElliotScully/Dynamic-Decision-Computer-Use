"""MiniWoB++ environment speaking the shared `ddcu.types` interface.

Wraps the Farama `miniwob` gymnasium envs. One Chrome instance is kept alive
and only relaunched when `reset` switches to a different task.

Coordinates: miniwob crops and rescales its screenshot to the task area in CSS
pixels (160x210 for standard tasks), and DOM boxes come from
`getBoundingClientRect`, so a DOM box is already in screenshot pixels. Points
for CLICK are also screenshot pixels and are sent as viewport coordinates.
"""

from __future__ import annotations

import os
import re
from collections.abc import Callable
from typing import Any

import gymnasium as gym
import miniwob
from miniwob.action import ActionSpaceConfig, ActionTypes
from miniwob.reward import get_raw_reward
from PIL import Image

from ddcu.env.browser_slots import BrowserSlot
from ddcu.env.history import History, short_name
from ddcu.env.factory import (
    DEFER_END_JS,
    FINISH_EPISODE_JS,
    PENDING_REWARD_JS,
    is_factory_task,
    make_env as make_factory_env,
)
from ddcu.types import DRAG_DIRECTIONS, KEYS, Action, ActionType, Candidate, Observation

gym.register_envs(miniwob)

# selenium-manager fetches the newest Chrome for Testing by default, which changes the
# renderer under us mid-project; pin one build for reproducible screenshots. (If resets
# hang in `core.startEpisodeReal()`, check `nvidia-smi` first: a wedged GPU driver
# blocks Chrome's canvas, see docs/results.md.)
os.environ.setdefault("SE_BROWSER_VERSION", "158.0.8127.91")

# ddcu key name -> miniwob PRESS_KEY syntax (see miniwob.selenium_actions.execute_press_key).
_MINIWOB_KEYS = {
    key: "C-" + key.removeprefix("Ctrl+").lower() if key.startswith("Ctrl+") else f"<{key}>"
    for key in KEYS
}

_ACTION_CONFIG = ActionSpaceConfig(
    action_types=[
        ActionTypes.NONE,
        ActionTypes.CLICK_COORDS,
        ActionTypes.CLICK_ELEMENT,
        ActionTypes.TYPE_TEXT,
        ActionTypes.FOCUS_ELEMENT_AND_TYPE_TEXT,
        ActionTypes.SCROLL_DOWN_COORDS,
        ActionTypes.SCROLL_UP_COORDS,
        ActionTypes.PRESS_KEY,
        ActionTypes.MOUSEDOWN_COORDS,
        ActionTypes.MOVE_COORDS,
        ActionTypes.MOUSEUP_COORDS,
    ],
    # Mouse-wheel pixels per SCROLL; social-media's 150 px feed keeps some overlap.
    scroll_amount=100,
    allowed_keys=tuple(_MINIWOB_KEYS.values()),
)
_SCROLL_ACTIONS = {"down": ActionTypes.SCROLL_DOWN_COORDS, "up": ActionTypes.SCROLL_UP_COORDS}

# Refs of elements from the latest observation (core.previousDOMInfo maps
# ref -> element) that are
# - scrollable: their content overflows;
# - draggable: movable items (jQuery UI draggables and sortable items, d3 v3
#   drag behaviors, which leave a `__onmousedown.drag` listener property) and
#   handles (slider and resize handles);
# - droppable: a place to drag something onto: movable items, jQuery UI
#   droppables, and the non-draggable leaf siblings of a draggable element
#   (e.g. the box that shapes are dragged into).
_ELEMENT_FLAGS_JS = """
var hasClass = function (el, classes) {
  return classes.some(function (c) { return el.classList.contains(c); });
};
var isMovable = function (el) {
  return hasClass(el, ['ui-draggable', 'ui-sortable-handle'])
      || Boolean(el['__onmousedown.drag']) || el.getAttribute('draggable') === 'true';
};
var isDraggable = function (el) {
  return isMovable(el) || hasClass(el, ['ui-slider-handle', 'ui-resizable-handle']);
};
var refs = Object.keys(core.previousDOMInfo).filter(function (ref) {
  return core.previousDOMInfo[ref] instanceof Element;
});
var scrollable = [], draggable = [], dropZones = [];
refs.forEach(function (ref) {
  var el = core.previousDOMInfo[ref];
  var overflow = getComputedStyle(el).overflowY;
  if ((overflow === 'auto' || overflow === 'scroll') && el.scrollHeight > el.clientHeight) {
    scrollable.push(Number(ref));
  }
  if (isDraggable(el)) {
    draggable.push(Number(ref));
    var siblings = el.parentElement ? el.parentElement.children : [];  // null once detached
    Array.prototype.forEach.call(siblings, function (sibling) {
      if (!isDraggable(sibling) && sibling.children.length === 0) dropZones.push(sibling);
    });
  }
});
var droppable = refs.filter(function (ref) {
  var el = core.previousDOMInfo[ref];
  return isMovable(el) || el.classList.contains('ui-droppable') || dropZones.indexOf(el) >= 0;
}).map(Number);
return [scrollable, draggable, droppable];
"""

# How far a directional DRAG moves its element, in screenshot pixels, and the
# number of intermediate pointer moves (sortable lists react to each move).
DRAG_DISTANCE = 30.0
DRAG_MOVES = 3
_DRAG_OFFSETS = {"up": (0.0, -1.0), "down": (0.0, 1.0), "left": (-1.0, 0.0), "right": (1.0, 0.0)}
assert set(_DRAG_OFFSETS) == set(DRAG_DIRECTIONS)

# enter-text-2: 'Type "emile" in all upper case letters ...'. The case-changed
# text is offered as an extra text option only for such tasks.
_CASE_REQUEST = re.compile(r'"([^"]+)" in all (upper|lower) case letters')

# miniwob ends episodes after a wall-clock limit (10 s for most tasks), which a
# reasoning policy cannot meet. We count steps instead and report latency
# separately, so the limit is raised far above any realistic episode.
DEFAULT_TIME_LIMIT_S = 3600.0


# miniwob tags for elements that accept typed text.
CHECKABLE_TAGS = frozenset({"input_checkbox", "input_radio"})
TEXT_INPUT_TAGS = frozenset(
    {"input_text", "input_password", "input_email", "input_search", "input_tel",
     "input_number", "input_url", "input_date", "input_time", "textarea"}
)


def gym_id(task: str) -> str:
    """Short task name ("click-button") -> gym id ("miniwob/click-button-v1")."""
    return f"miniwob/{task}-v1"


def build_candidates(dom_elements, width: int, height: int,
                     scrollable_refs: frozenset[int] = frozenset(),
                     draggable_refs: frozenset[int] = frozenset(),
                     droppable_refs: frozenset[int] = frozenset()) -> list[Candidate]:
    """Visible leaf DOM elements, then containers that are scrollable, draggable,
    droppable or focused (e.g. a contenteditable editor), with boxes clipped to
    the screenshot. Containers come last so leaf indices don't depend on them.

    Scrollable leaves (e.g. a textarea with long text) are marked too: their
    text is already in the candidate, but some tasks need them scrolled.
    """
    leaves = [el for el in dom_elements if el["flags"][3]]  # is_leaf
    containers = [
        el for el in dom_elements
        if not el["flags"][3] and (
            int(el["ref"]) in scrollable_refs | draggable_refs | droppable_refs
            or (el["flags"][0] and el["tag"] != "body")  # focused
        )
    ]
    candidates = []
    for el in leaves + containers:
        is_container = not el["flags"][3]
        left, top = float(el["left"][0]), float(el["top"][0])
        x0, y0 = max(left, 0.0), max(top, 0.0)
        x1 = min(left + float(el["width"][0]), float(width))
        y1 = min(top + float(el["height"][0]), float(height))
        if x1 <= x0 or y1 <= y0:
            continue
        text = _element_text(el)
        hint = "" if text else el["classes"]
        if not hint and is_container:
            hint = el["id"]  # containers often have only an id, e.g. social-media's "area"
        candidates.append(
            Candidate(
                index=len(candidates),
                ref=int(el["ref"]),
                role=el["tag"],
                text=text,
                bbox=(x0, y0, x1, y1),
                editable=el["tag"] in TEXT_INPUT_TAGS,
                focused=bool(el["flags"][0]),
                checked=el["value"] == "True" if el["tag"] in CHECKABLE_TAGS else None,
                hint=hint,
                scrollable=int(el["ref"]) in scrollable_refs,
                draggable=int(el["ref"]) in draggable_refs,
                droppable=int(el["ref"]) in droppable_refs,
                options=tuple(o for o in el.get("options", ()) if o),
            )
        )
    return candidates


def _element_text(el) -> str:
    if el["tag"] in CHECKABLE_TAGS:
        return el["text"]  # miniwob reports the checked state as the value
    return el["text"] or el["value"]


def build_text_options(utterance: str, fields) -> list[str]:
    """Field values, plus the case-changed text when the task asks for it."""
    options = [value for _, value in fields]
    match = _CASE_REQUEST.search(utterance)
    if match:
        text, case = match.groups()
        options.append(text.upper() if case == "upper" else text.lower())
    return list(dict.fromkeys(options))


def describe_action(
    action: Action, candidates: list[Candidate], describe: Callable[[Candidate], str] | None = None
) -> str:
    """Name the target by role and text so the description stays valid after
    candidate indices change. `describe` formats elements (default: short
    role + text, as used in the history)."""
    describe = describe or _describe_candidate
    if action.type == ActionType.DONE:
        return "done"
    if action.type == ActionType.PRESS_KEY:
        return f"press {action.text}"
    if action.candidate is not None:
        target = describe(candidates[action.candidate])
    else:
        target = _describe_point(action.point)
    if action.type == ActionType.TYPE:
        return f'type "{action.text}" into {target}'
    if action.type == ActionType.SCROLL:
        return f"scroll {action.text} {target}"
    if action.type == ActionType.DRAG:
        if action.target is not None:
            return f"drag {target} to {describe(candidates[action.target])}"
        if action.point is not None and action.candidate is not None:
            return f"drag {target} to {_describe_point(action.point)}"
        return f"drag {target} {action.text}"
    return f"click {target}"


def _describe_candidate(c: Candidate) -> str:
    return short_name(c)


def _describe_point(point) -> str:
    return f"point ({point[0]:.0f}, {point[1]:.0f})"


def _center(bbox) -> tuple[float, float]:
    x0, y0, x1, y1 = bbox
    return (x0 + x1) / 2, (y0 + y1) / 2


class MiniWoBEnv:
    def __init__(self, time_limit_s: float = DEFAULT_TIME_LIMIT_S, history: str = "v2",
                 previous_screen: bool = False):
        """`history`: action history style (ddcu.env.history). `previous_screen`: observations also
        carry the screen before the last action (Observation.previous_screenshot)."""
        self.time_limit_s = time_limit_s
        self.history_style = history
        self.previous_screen = previous_screen
        self._previous: Image.Image | None = None
        self.task: str | None = None
        self._env: gym.Env | None = None
        self._obs: Observation | None = None
        self._history = History(history)
        self._slot = BrowserSlot()

    def reset(self, task: str, seed: int, defer_end: bool = False) -> Observation:
        """Start an episode. With `defer_end` (factory tasks only), `core.endEpisode` does not end
        it: the page stays on its final screen and the reward waits in `pending_reward()` until
        `finish_episode()`."""
        if defer_end and not is_factory_task(task):
            raise ValueError(f"defer_end is only for factory tasks, got {task!r}")
        if task != self.task:
            self.close()
            self._slot.acquire()
            if is_factory_task(task):
                self._env = make_factory_env(task, _ACTION_CONFIG, get_raw_reward)
            else:
                self._env = gym.make(gym_id(task), action_space_config=_ACTION_CONFIG,
                                     reward_processor=get_raw_reward)
            self.task = task
        else:
            # Tasks keep state across episodes on one page (focus, scroll
            # offsets, widget state), so start every episode on a fresh page,
            # as a new browser would. This keeps replay deterministic.
            self._driver().refresh()
        self._driver().execute_script(f"core.EPISODE_MAX_TIME = {int(self.time_limit_s * 1000)};")
        if defer_end:
            self._driver().execute_script(DEFER_END_JS)
        raw, _ = self._env.reset(seed=seed)
        self._history = History(self.history_style)
        self._previous = None
        self._obs = self._convert(raw, step=0)
        return self._obs

    def step(self, action: Action) -> tuple[Observation, float, bool, bool, dict[str, Any]]:
        """Execute `action`. Reward is miniwob's raw reward (-1..1, 0 until done)."""
        if self._obs is None:
            raise RuntimeError("call reset() first")
        raw, reward, terminated, truncated, info = None, 0.0, False, False, {}
        miniwob_actions = self._to_miniwob(action)  # validates before recording
        self._history.add(action, self._obs.candidates)
        self._previous = self._obs.screenshot
        for miniwob_action in miniwob_actions:
            raw, reward, terminated, truncated, info = self._env.step(miniwob_action)
            if terminated:
                break
        info.pop("root_dom", None)
        self._obs = self._convert(raw, step=self._obs.step + 1, task=self._obs.task)
        return self._obs, float(reward), terminated, truncated, info

    def observe(self) -> tuple[Observation, float, bool]:
        """Re-read the screen without acting, e.g. after waiting for async updates.
        Returns (observation, reward, terminated); the episode may have ended
        since the last step (a delayed submit)."""
        if self._obs is None:
            raise RuntimeError("call reset() first")
        instance = self._env.unwrapped.instance
        metadata = instance.get_metadata()
        if metadata["done"]:
            raw = instance.get_empty_observation()
        else:
            raw, _ = instance.get_observation(use_cached_fields=True)
        self._obs = self._convert(raw, step=self._obs.step, task=self._obs.task)
        return self._obs, float(instance.reward_processor(metadata)), bool(metadata["done"])

    def pending_reward(self) -> float | None:
        """The reward the page reported with a deferred end (see `reset`), or None if it has not."""
        reward = self._driver().execute_script(PENDING_REWARD_JS)
        return None if reward is None else float(reward)

    def finish_episode(self) -> tuple[Observation, float, bool]:
        """End a deferred episode for real with its stored reward, as `observe()` reports it."""
        self._driver().execute_script(FINISH_EPISODE_JS)
        return self.observe()

    def execute_script(self, script: str, *args):
        """Run JavaScript in the task page (e.g. to inject a fault)."""
        return self._driver().execute_script(script, *args)

    def browser_errors(self) -> list[str]:
        """SEVERE console messages (uncaught exceptions, failed loads) since the last call."""
        logs = self._driver().get_log("browser")
        return [entry["message"] for entry in logs if entry["level"] == "SEVERE"]

    def close(self) -> None:
        if self._env is not None:
            self._env.close()
        self._slot.release()
        self._env, self.task, self._obs = None, None, None

    def __enter__(self) -> MiniWoBEnv:
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def _driver(self):
        return self._env.unwrapped.instance.driver

    def _convert(self, raw, step: int, task: str | None = None) -> Observation:
        screenshot = Image.fromarray(raw["screenshot"])
        scrollable_refs, draggable_refs, droppable_refs = self._element_flags()
        candidates = build_candidates(raw["dom_elements"], *screenshot.size,
                                      scrollable_refs=scrollable_refs,
                                      draggable_refs=draggable_refs,
                                      droppable_refs=droppable_refs)
        self._history.settle(candidates)
        return Observation(
            # The terminal miniwob observation is blank, so keep the task text.
            task=raw["utterance"] or task or "",
            screenshot=screenshot,
            candidates=candidates,
            text_options=build_text_options(raw["utterance"], raw["fields"]),
            step=step,
            history=self._history.lines(),
            previous_screenshot=self._previous if self.previous_screen else None,
        )

    def _element_flags(self) -> tuple[frozenset[int], frozenset[int], frozenset[int]]:
        """(scrollable, draggable, droppable) refs for the latest observation."""
        return tuple(frozenset(refs) for refs in self._driver().execute_script(_ELEMENT_FLAGS_JS))

    def _to_miniwob(self, action: Action) -> list[dict]:
        """Translate one ddcu Action into the miniwob actions that perform it."""
        make = self._env.unwrapped.create_action
        if action.type == ActionType.DONE:
            return [make(ActionTypes.NONE)]
        if action.type == ActionType.PRESS_KEY:
            if action.text not in _MINIWOB_KEYS:
                raise ValueError(f"PRESS_KEY key must be one of {list(_MINIWOB_KEYS)}, got {action.text!r}")
            key_index = _ACTION_CONFIG.allowed_keys.index(_MINIWOB_KEYS[action.text])
            return [make(ActionTypes.PRESS_KEY, key=key_index)]

        if action.candidate is not None:
            candidates = self._obs.candidates
            if not 0 <= action.candidate < len(candidates):
                raise ValueError(f"candidate {action.candidate} not in 0..{len(candidates) - 1}")
            target = candidates[action.candidate]
            # Text pseudo-elements (negative refs) are not DOM elements and
            # cannot be clicked by ref, so they are clicked at their center.
            ref, point = (target.ref, None) if target.ref > 0 else (None, _center(target.bbox))
        else:
            ref, point = None, action.point

        if action.type == ActionType.CLICK:
            if ref is not None:
                return [make(ActionTypes.CLICK_ELEMENT, ref=ref)]
            if point is None:
                raise ValueError("CLICK needs a candidate or a point")
            return [make(ActionTypes.CLICK_COORDS, coords=_coords(point))]

        if action.type == ActionType.SCROLL:
            if action.text not in _SCROLL_ACTIONS:
                raise ValueError(f"SCROLL direction must be one of {list(_SCROLL_ACTIONS)}, got {action.text!r}")
            # The wheel scrolls whatever is under the pointer, so aim at the center.
            if action.candidate is not None:
                point = _center(target.bbox)
            if point is None:
                raise ValueError("SCROLL needs a candidate or a point")
            return [make(_SCROLL_ACTIONS[action.text], coords=_coords(point))]

        if action.type == ActionType.DRAG:
            if action.candidate is None:
                raise ValueError("DRAG needs a candidate to drag")
            return self._drag(_center(target.bbox), self._drag_destination(action, target))

        if action.type == ActionType.TYPE:
            text = action.text or ""
            if ref is not None:
                return [make(ActionTypes.FOCUS_ELEMENT_AND_TYPE_TEXT, ref=ref, text=text)]
            type_text = make(ActionTypes.TYPE_TEXT, text=text)
            if point is None:  # type into whatever has focus
                return [type_text]
            return [make(ActionTypes.CLICK_COORDS, coords=_coords(point)), type_text]

        raise ValueError(f"unknown action type {action.type}")

    def _drag_destination(self, action: Action, source: Candidate) -> tuple[float, float]:
        if action.target is not None:
            candidates = self._obs.candidates
            if not 0 <= action.target < len(candidates):
                raise ValueError(f"target {action.target} not in 0..{len(candidates) - 1}")
            return _center(candidates[action.target].bbox)
        if action.point is not None:
            return action.point
        if action.text not in _DRAG_OFFSETS:
            raise ValueError(f"DRAG needs a target, a point or a direction in {list(_DRAG_OFFSETS)}")
        (x, y), (dx, dy) = _center(source.bbox), _DRAG_OFFSETS[action.text]
        width, height = self._obs.screenshot.size
        return (min(max(x + dx * DRAG_DISTANCE, 0.0), width - 1.0),
                min(max(y + dy * DRAG_DISTANCE, 0.0), height - 1.0))

    def _drag(self, start, end) -> list[dict]:
        """Press at `start`, move there in DRAG_MOVES steps, release at `end`."""
        make = self._env.unwrapped.create_action
        moves = [
            (start[0] + (end[0] - start[0]) * i / DRAG_MOVES, start[1] + (end[1] - start[1]) * i / DRAG_MOVES)
            for i in range(1, DRAG_MOVES)
        ]
        return (
            [make(ActionTypes.MOUSEDOWN_COORDS, coords=_coords(start))]
            + [make(ActionTypes.MOVE_COORDS, coords=_coords(p)) for p in moves]
            + [make(ActionTypes.MOUSEUP_COORDS, coords=_coords(end))]
        )


def _coords(point) -> list[float]:
    return [float(point[0]), float(point[1])]
