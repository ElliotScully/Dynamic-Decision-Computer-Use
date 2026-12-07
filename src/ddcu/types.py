"""Shared interfaces between environments, policies, and evaluation.

Every module talks in these types so environments and policies can be swapped
independently. Coordinates are screenshot pixels, origin top-left.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum
from typing import Literal, Protocol

from PIL import Image

BBox = tuple[float, float, float, float]  # x0, y0, x1, y1
Point = tuple[float, float]


@dataclass(frozen=True)
class Candidate:
    """An actionable UI element offered to the decide path as a typed choice."""

    index: int  # label shown to the model, e.g. "[3]"; dense from 0
    ref: int  # environment-specific element handle
    role: str  # tag or a11y role, e.g. "button", "input_text"
    text: str  # visible text / value, may be empty
    bbox: BBox
    editable: bool = False  # accepts typed text, so it gets TYPE choices
    focused: bool = False
    checked: bool | None = None  # None for elements that can't be checked
    hint: str = ""  # e.g. CSS classes, to tell apart elements with no text (icons)
    scrollable: bool = False  # its content overflows, so it gets SCROLL choices
    draggable: bool = False  # can be dragged (jQuery UI / d3 drag), so it gets DRAG choices
    droppable: bool = False  # a place to drag things onto, so it is a DRAG destination
    options: tuple[str, ...] = ()  # a native <select>'s option texts; TYPE one to choose it


@dataclass
class Observation:
    task: str  # natural-language instruction
    screenshot: Image.Image
    candidates: list[Candidate]
    # Strings the agent may need to type (e.g. quoted fields from the task),
    # so TYPE actions can also be answered as a typed choice.
    text_options: list[str] = field(default_factory=list)
    step: int = 0
    # Earlier actions this episode, described by element (not by index, since
    # indices change between steps), oldest first.
    history: list[str] = field(default_factory=list)
    # The screen before the last action, shown next to the current one (before/after) when the
    # environment is asked for it; None on the first step and by default.
    previous_screenshot: Image.Image | None = None


class ActionType(StrEnum):
    CLICK = "click"
    TYPE = "type"  # click target, then type text
    SCROLL = "scroll"  # scroll a candidate container; text is "down" or "up"
    PRESS_KEY = "press_key"  # press one of KEYS on the focused element; text is the key
    DRAG = "drag"  # drag a candidate to a target candidate, a point, or a direction
    DONE = "done"  # agent believes the task is finished / no-op


SCROLL_DIRECTIONS = ("down", "up")  # Action.text values for SCROLL
DRAG_DIRECTIONS = ("up", "down", "left", "right")  # Action.text values for a directional DRAG
# Action.text values for PRESS_KEY: the keys MiniWoB tasks need, kept small so
# they cost few choices.
KEYS = ("Enter", "Tab", "Backspace", "Escape", "Space",
        "ArrowUp", "ArrowDown", "ArrowLeft", "ArrowRight", "Ctrl+A", "Ctrl+C", "Ctrl+V")


@dataclass(frozen=True)
class Action:
    type: ActionType
    candidate: int | None = None  # Candidate.index, for Choice-typed actions
    point: Point | None = None  # for Box-typed actions without a candidate; DRAG destination
    text: str | None = None  # TYPE text; SCROLL/DRAG direction; PRESS_KEY key
    target: int | None = None  # DRAG destination Candidate.index


Path = Literal["decide", "reason"]


@dataclass
class Decision:
    """One policy step: the action plus what it cost to produce."""

    action: Action
    confidence: float  # calibrated probability the action is correct
    path: Path
    reasoning: str | None = None
    tokens_generated: int = 0
    input_tokens: int = 0
    visual_tokens: int = 0
    latency_s: float = 0.0
    # Full distribution over the typed choices (description -> probability),
    # needed for calibration metrics and gate training.
    choice_probs: dict[str, float] | None = None
    escalated: bool = False  # decide ran first, then the step escalated to reason


class Policy(Protocol):
    def reset(self) -> None: ...

    def act(self, obs: Observation) -> Decision: ...


@dataclass
class EpisodeResult:
    task_name: str
    seed: int
    reward: float
    success: bool
    decisions: list[Decision]
