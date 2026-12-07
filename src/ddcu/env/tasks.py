"""v2 MiniWoB++ task suite, its groups, and the held-out split.

Every task here can be solved with the v2 typed choices: CLICK, TYPE (of a
text option), SCROLL, PRESS_KEY, DRAG and DONE. Left out, with the reason:

- free-form drawing or clicking an exact point on a canvas/SVG: bisect-angle,
  circle-center, draw-circle, draw-line, right-angle, find-midpoint,
  use-colorwheel, use-colorwheel-2, drag-cube, hot-cold
- typing text that is not a text option (computed answers, words read off
  the screen, shell commands): simple-algebra, simple-arithmetic,
  visual-addition, guess-number, find-word, read-table, read-table-2,
  scroll-text, text-transform, terminal
- selecting text or ctrl-clicking: highlight-text, highlight-text-2,
  text-editor, click-scroll-list
- broken in our observation: choose-list (native <select> has no visible
  options), drag-items-grid (no elements on screen)
- timing-based: stock-market (prices animate on a timer)
- usually longer than the 10-step budget: sign-agreement (10-20 scrolls of a
  long agreement), use-slider-2 (three sliders set with key presses),
  number-checkboxes (a digit drawn with 10+ checkboxes), click-checkboxes-large
  (up to 12 boxes to tick)

docs/tasks.md lists every task with its group, split, replayability and the
action types it needs. Names are short miniwob names; see `miniwob_env.gym_id`.
"""

from __future__ import annotations

import hashlib

# The answer can be read off the first screen; one or two clicks.
EVALUATION_TASKS = [
    "click-button",
    "click-link",
    "click-tab",
    "click-test",
    "click-test-2",
    "click-test-transfer",
    "click-dialog",
    "click-dialog-2",
    "click-widget",
    "click-color",
    "click-shape",
    "identify-shape",
    "count-shape",
    "count-sides",
    "grid-coordinate",
    "unicode-test",
    "focus-text",
    "focus-text-2",
    "click-option",
    "click-checkboxes",
    "click-checkboxes-transfer",
    "click-shades",
    "buy-ticket",
]

# Several dependent actions, typing, hidden state, or a small inference step.
MULTISTEP_TASKS = [
    "click-checkboxes-soft",
    "click-tab-2",
    "click-tab-2-easy",
    "click-tab-2-medium",
    "click-tab-2-hard",
    "click-collapsible",
    "click-collapsible-nodelay",
    "click-collapsible-2",
    "click-collapsible-2-nodelay",
    "click-button-sequence",
    "click-menu",
    "click-menu-2",
    "click-pie",
    "click-pie-nodelay",
    "ascending-numbers",
    "find-greatest",
    "odd-or-even",
    "navigate-tree",
    "tic-tac-toe",
    "generate-number",
    "login-user",
    "login-user-popup",
    "enter-text",
    "enter-text-dynamic",
    "enter-password",
    "enter-text-2",
    "enter-date",
    "enter-time",
    "form-sequence-2",
    "form-sequence-3",
    "use-spinner",
    "choose-date",
    "choose-date-easy",
    "choose-date-medium",
    "choose-date-nodelay",
    "multi-layouts",
    "multi-orderings",
    "email-inbox",
    "email-inbox-noscroll",
    "email-inbox-delete",
    "email-inbox-forward",
    "email-inbox-forward-nl",
    "email-inbox-forward-nl-turk",
    "email-inbox-important",
    "email-inbox-nl-turk",
    "email-inbox-reply",
    "email-inbox-star-reply",
    "search-engine",
    "phone-book",
    "order-food",
    "daily-calendar",
    "social-media",
    "social-media-all",
    "social-media-some",
    "scroll-text-2",
    "book-flight",
    "book-flight-nodelay",
]

# Need PRESS_KEY (copying text, opening an autocomplete list, nudging a slider).
KEYBOARD_TASKS = [
    "copy-paste",
    "copy-paste-2",
    "use-autocomplete",
    "use-autocomplete-nodelay",
    "use-slider",
    "form-sequence",
]

# Need DRAG.
DRAG_TASKS = [
    "drag-box",
    "drag-circle",
    "drag-single-shape",
    "drag-items",
    "drag-sort-numbers",
    "drag-shapes",
    "drag-shapes-2",
    "resize-textarea",
]

TASK_GROUPS: dict[str, str] = {
    **{task: "evaluation" for task in EVALUATION_TASKS},
    **{task: "multistep" for task in MULTISTEP_TASKS},
    **{task: "keyboard" for task in KEYBOARD_TASKS},
    **{task: "drag" for task in DRAG_TASKS},
}

# Replaying the same actions does not reproduce the same screens for these
# (checked across fresh and reused browsers by scripts/check_tasks.py; mostly
# animations caught mid-way), so stateless teacher sessions skip them.
# See docs/tasks.md.
NON_REPLAYABLE_TASKS = frozenset({
    "book-flight-nodelay",
    "choose-date",
    "choose-date-easy",
    "choose-date-medium",
    "click-collapsible",
    "click-collapsible-2",
    "click-pie",
    # Its initial screen depends on render timing under load (seen 2026-12-02).
    "click-pie-nodelay",
})

# Variants that are the same task with a different timing or difficulty share a
# family, so a held-out task never has a near-copy in training.
_VARIANT_SUFFIXES = ("-nodelay", "-easy", "-medium", "-hard")
# Fixed once the v2 suite was settled: with it every group has held-out tasks
# and about 20% of all tasks are held out. Changing it reshuffles the split.
HELDOUT_SALT = "ddcu-heldout-0"
HELDOUT_BUCKETS = 5  # one bucket in five, ~20%


def task_family(task: str) -> str:
    """click-tab-2-hard -> click-tab-2; choose-date-nodelay -> choose-date."""
    for suffix in _VARIANT_SUFFIXES:
        task = task.removesuffix(suffix)
    return task


def is_heldout(task: str) -> bool:
    """A fixed hash of the task family, so a task's split never depends on
    which other tasks are in the suite."""
    digest = hashlib.sha256(f"{HELDOUT_SALT}:{task_family(task)}".encode()).digest()
    return int.from_bytes(digest[:8], "big") % HELDOUT_BUCKETS == 0


# Held-out tasks are never used for training data (teacher sessions, screens,
# self-traces); they measure generalization to unseen tasks.
HELDOUT_TASKS = [task for task in TASK_GROUPS if is_heldout(task)]
TRAIN_TASKS = [task for task in TASK_GROUPS if not is_heldout(task)]
