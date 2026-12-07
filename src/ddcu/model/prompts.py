"""Prompt format shared by the decide and reason paths.

The model sees the screenshot, the task, the numbered candidate elements and a
lettered list of typed choices. Both paths answer with the same line,
`Answer: <label>`, where each label is a single tokenizer token (" A", " B",
..., " AA", ...). The decide path reads the label distribution from the token
right after "Answer:"; the reason path writes its reasoning first.

Choices per screen: click every candidate; type each text option into each
editable candidate, and each of a <select>'s options into it; scroll scrollable containers up/down; when some candidate
has keyboard focus, press one of the few `KEYS`; drag each draggable candidate
onto every other droppable candidate or one step in each direction; done.
"""

from __future__ import annotations

import string
from dataclasses import dataclass
from functools import cache

from ddcu.types import (
    DRAG_DIRECTIONS,
    KEYS,
    SCROLL_DIRECTIONS,
    Action,
    ActionType,
    Candidate,
    Observation,
)

# Bump whenever choices or prompt text change for any screen, so traces and
# models trained on an older format are not mixed with the new one.
# 1: click/type/scroll/done. 2: adds press-key and drag choices.
PROMPT_VERSION = 2

ANSWER_PREFIX = "Answer:"

DECIDE_INSTRUCTION = (
    "Pick the choice that best advances the task. "
    f"Reply with only the line `{ANSWER_PREFIX} <letter>`."
)
REASON_INSTRUCTION = (
    "Think step by step about the screen and the task, then pick the choice that "
    f"best advances the task. End with a final line `{ANSWER_PREFIX} <letter>`."
)


@dataclass(frozen=True)
class Choice:
    label: str  # e.g. "C"; shown in the prompt and read back as " C"
    action: Action
    description: str


@cache
def _label_pool(tokenizer) -> tuple[str, ...]:
    """Uppercase labels whose " <label>" form is one token, A-Z then AA-ZZ."""
    singles = list(string.ascii_uppercase)
    doubles = [a + b for a in string.ascii_uppercase for b in string.ascii_uppercase]
    return tuple(
        label for label in singles + doubles
        if len(tokenizer.encode(" " + label, add_special_tokens=False)) == 1
    )


def label_token_ids(tokenizer, choices: list[Choice]) -> list[int]:
    ids = [tokenizer.encode(" " + c.label, add_special_tokens=False) for c in choices]
    assert all(len(i) == 1 for i in ids), "every label must be a single token"
    return [i[0] for i in ids]


def build_choices(obs: Observation, tokenizer) -> list[Choice]:
    actions: list[tuple[Action, str]] = []
    for cand in obs.candidates:
        actions.append((Action(ActionType.CLICK, candidate=cand.index), f"click [{cand.index}]"))
    for cand in obs.candidates:
        texts = select_options(cand, obs.text_options) if cand.options else obs.text_options if cand.editable else []
        for text in texts:
            actions.append((
                Action(ActionType.TYPE, candidate=cand.index, text=text),
                f'type "{text}" into [{cand.index}]',
            ))
    for cand in obs.candidates:
        if cand.scrollable:
            for direction in SCROLL_DIRECTIONS:
                actions.append((
                    Action(ActionType.SCROLL, candidate=cand.index, text=direction),
                    f"scroll {direction} [{cand.index}]",
                ))
    if any(cand.focused for cand in obs.candidates):
        for key in KEYS:
            actions.append((Action(ActionType.PRESS_KEY, text=key), f"press {key}"))
    for cand in obs.candidates:
        if cand.draggable:
            for other in obs.candidates:
                if other.droppable and other.index != cand.index:
                    actions.append((
                        Action(ActionType.DRAG, candidate=cand.index, target=other.index),
                        f"drag [{cand.index}] to [{other.index}]",
                    ))
            for direction in DRAG_DIRECTIONS:
                actions.append((
                    Action(ActionType.DRAG, candidate=cand.index, text=direction),
                    f"drag [{cand.index}] {direction}",
                ))
    actions.append((Action(ActionType.DONE), "done (task is complete)"))

    pool = _label_pool(tokenizer)
    if len(actions) > len(pool):
        raise ValueError(f"{len(actions)} choices exceed {len(pool)} single-token labels")
    return [Choice(label, action, desc) for label, (action, desc) in zip(pool, actions)]


MAX_SELECT_OPTIONS = 12  # options offered per <select>, to keep the choice list short


def select_options(c: Candidate, text_options: list[str]) -> list[str]:
    """The options of a <select> offered as TYPE choices: all of them, or for a long list the
    ones the task mentions first, then the list's start."""
    if len(c.options) <= MAX_SELECT_OPTIONS:
        return list(c.options)
    wanted = {t.lower() for t in text_options}
    ranked = sorted(c.options, key=lambda o: o.lower() not in wanted)
    return ranked[:MAX_SELECT_OPTIONS]


def element_line(c: Candidate) -> str:
    """`[i] role "text" @(x,y)` plus state, with the center in screenshot pixels."""
    x0, y0, x1, y1 = c.bbox
    parts = [f'[{c.index}] {c.role} "{c.text}" @({(x0 + x1) / 2:.0f},{(y0 + y1) / 2:.0f})']
    if c.hint:
        parts.append(f"({c.hint})")
    if c.checked is not None:
        parts.append("checked" if c.checked else "unchecked")
    if c.focused:
        parts.append("focused")
    if c.scrollable:
        parts.append("scrollable")
    if c.draggable:
        parts.append("draggable")
    if c.droppable:
        parts.append("droppable")
    if c.options:
        shown = ", ".join(f'"{o}"' for o in c.options[:MAX_SELECT_OPTIONS])
        more = f" +{len(c.options) - MAX_SELECT_OPTIONS} more" if len(c.options) > MAX_SELECT_OPTIONS else ""
        parts.append(f"options: {shown}{more}")
    return " ".join(parts)


def state_text(obs: Observation) -> str:
    """Task, history and elements: the prompt text before the choices."""
    elements = "\n".join(element_line(c) for c in obs.candidates)
    history = "\n".join(f"{i}. {h}" for i, h in enumerate(obs.history, 1))
    return (
        f"Task: {obs.task}\n\n"
        f"Previous actions:\n{history or '(none)'}\n\n"
        f"Elements on screen:\n{elements or '(none)'}"
    )


def _user_text(obs: Observation, choices: list[Choice], instruction: str) -> str:
    options = "\n".join(f"{c.label}: {c.description}" for c in choices)
    return f"{state_text(obs)}\n\nChoices:\n{options}\n\n{instruction}"


PREVIOUS_SCREEN_SCALE = 0.5  # the previous screen is shown at half size (about 1/4 of the tokens)


def _user_message(obs: Observation, choices: list[Choice], instruction: str) -> dict:
    """The screenshot (after the previous one, when the observation has it) and the prompt text.
    The text always comes last."""
    media = [{"type": "image", "image": obs.screenshot}]
    if obs.previous_screenshot is not None:
        prev = obs.previous_screenshot
        size = (max(1, round(prev.width * PREVIOUS_SCREEN_SCALE)), max(1, round(prev.height * PREVIOUS_SCREEN_SCALE)))
        media = [
            {"type": "text", "text": "Screen before your last action:"},
            {"type": "image", "image": prev.resize(size)},
            {"type": "text", "text": "Current screen:"},
            *media,
        ]
    return {"role": "user", "content": [*media, {"type": "text", "text": _user_text(obs, choices, instruction)}]}


def decide_messages(obs: Observation, choices: list[Choice]) -> list[dict]:
    """Decide prompt, with the assistant turn pre-filled up to "Answer:"."""
    return [
        _user_message(obs, choices, DECIDE_INSTRUCTION),
        {"role": "assistant", "content": [{"type": "text", "text": ANSWER_PREFIX}]},
    ]


def reason_messages(obs: Observation, choices: list[Choice]) -> list[dict]:
    """Reason prompt; the model writes the assistant turn itself."""
    return [_user_message(obs, choices, REASON_INSTRUCTION)]


def conditioned_messages(obs: Observation, choices: list[Choice], reasoning: str) -> list[dict]:
    """Reason prompt plus given reasoning, pre-filled up to the final "Answer:"."""
    text = f"{reasoning.rstrip()}\n{ANSWER_PREFIX}" if reasoning.strip() else ANSWER_PREFIX
    return [
        _user_message(obs, choices, REASON_INSTRUCTION),
        {"role": "assistant", "content": [{"type": "text", "text": text}]},
    ]
