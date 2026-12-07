"""The action history shown to the model: one line per earlier action, oldest first.

Each line names the action's target so it stays valid after candidate indices change, and says
when the action changed nothing on screen, so the model can tell a loop from progress:

    1. click checkbox "" @(40,212)
    2. click button "Next" -> no change (x3)

- A target whose short name (role + text) is shared by another element on the same screen
  gets its centre appended, so ticking three different empty checkboxes reads as three
  different actions.
- "no change" compares the element lists before and after the action (role, text or value,
  position, checked, focused). Purely visual changes (a canvas, a colour) are not seen, and a
  copy (Ctrl+C) changes nothing by design.
- Identical consecutive lines are merged into one with a count.

Environments build it with `History` (style "v1" keeps the older plain format for models
trained on it); `rewrite_episode_histories` re-renders the history of
saved trace records from their own candidates and actions, so old traces train on this format.
"""

from __future__ import annotations

from collections.abc import Sequence

from ddcu.types import Action, ActionType, Candidate

HISTORY_TEXT_CHARS = 40  # element text kept per history line
NO_CHANGE = "-> no change"

ScreenKey = tuple


def short_name(c: Candidate) -> str:
    text = c.text if len(c.text) <= HISTORY_TEXT_CHARS else c.text[:HISTORY_TEXT_CHARS] + "..."
    return f'{c.role} "{text}"' + (f" ({c.hint})" if c.hint else "")


def _center(c: Candidate) -> str:
    x0, y0, x1, y1 = c.bbox
    return f"@({(x0 + x1) / 2:.0f},{(y0 + y1) / 2:.0f})"


def unique_names(candidates: Sequence[Candidate]) -> dict[int, str]:
    """Candidate index -> short name, plus its centre when another element shares the name."""
    names = {c.index: short_name(c) for c in candidates}
    counts: dict[str, int] = {}
    for name in names.values():
        counts[name] = counts.get(name, 0) + 1
    return {c.index: names[c.index] + (f" {_center(c)}" if counts[names[c.index]] > 1 else "")
            for c in candidates}


def describe(action: Action, candidates: Sequence[Candidate], unique: bool = True) -> str:
    """The action, naming elements by `unique_names` (by `short_name` alone if not `unique`)."""
    names = unique_names(candidates) if unique else {c.index: short_name(c) for c in candidates}
    if action.type == ActionType.DONE:
        return "done"
    if action.type == ActionType.PRESS_KEY:
        return f"press {action.text}"
    target = names[action.candidate] if action.candidate is not None else _point(action.point)
    if action.type == ActionType.TYPE:
        return f'type "{action.text}" into {target}'
    if action.type == ActionType.SCROLL:
        return f"scroll {action.text} {target}"
    if action.type == ActionType.DRAG:
        if action.target is not None:
            return f"drag {target} to {names[action.target]}"
        if action.point is not None and action.candidate is not None:
            return f"drag {target} to {_point(action.point)}"
        return f"drag {target} {action.text}"
    return f"click {target}"


def _point(point) -> str:
    return f"point ({point[0]:.0f}, {point[1]:.0f})"


def screen_key(candidates: Sequence[Candidate]) -> ScreenKey:
    """What "no change" compares: every element's role, text, rounded box and state."""
    return tuple((c.role, c.text, tuple(round(v) for v in c.bbox), c.checked, c.focused)
                 for c in candidates)


def render(entries: Sequence[tuple[str, bool]]) -> list[str]:
    """(description, changed) per action -> history lines, identical neighbours merged."""
    lines: list[str] = []
    counts: list[int] = []
    for text, changed in entries:
        line = text if changed else f"{text} {NO_CHANGE}"
        if lines and lines[-1] == line:
            counts[-1] += 1
        else:
            lines.append(line)
            counts.append(1)
    return [line if n == 1 else f"{line} (x{n})" for line, n in zip(lines, counts)]


HISTORY_STYLES = ("v2", "v1")  # v1: the format models up to SFT-f / sft-h were trained on


class History:
    """An episode's actions and whether each changed the screen. Style "v1" renders the older
    format: one plain description per action, no positions, no change marks, no merging."""

    def __init__(self, style: str = "v2") -> None:
        if style not in HISTORY_STYLES:
            raise ValueError(f"history style must be one of {HISTORY_STYLES}, got {style!r}")
        self.style = style
        self._entries: list[tuple[str, bool]] = []
        self._actions: list[str] = []
        self._before: ScreenKey | None = None

    def add(self, action: Action, candidates: Sequence[Candidate]) -> None:
        """Record `action`, about to be performed on the screen with these `candidates`."""
        self._entries.append((describe(action, candidates), True))
        self._actions.append(describe(action, candidates, unique=self.style == "v2"))
        self._before = screen_key(candidates)

    def settle(self, candidates: Sequence[Candidate]) -> None:
        """The screen after the last action (call again if it is re-read later)."""
        if self._entries:
            self._entries[-1] = (self._entries[-1][0], screen_key(candidates) != self._before)

    def lines(self) -> list[str]:
        return render(self._entries) if self.style == "v2" else self.actions()

    def actions(self) -> list[str]:
        """One description per action, unmerged (for logs, reports and the v1 history)."""
        return list(self._actions)


def rewrite_episode_histories(records: list[dict]) -> int:
    """Re-render `observation.history` of one episode's trace records, in place.

    The records must hold the actions that were performed (oracle and teacher traces do). Step k's
    history is rebuilt from steps 0..k-1 when all of them are present; otherwise it is left as it
    was. Returns how many records were rewritten.
    """
    by_step = {r["step"]: r for r in records}
    rewritten = 0
    for record in records:
        k = record["step"]
        if any(i not in by_step for i in range(k + 1)):
            continue
        entries = []
        for i in range(k):
            before = _candidates(by_step[i])
            after = _candidates(by_step[i + 1])
            entries.append((describe(_action(by_step[i]["action"]), before),
                            screen_key(before) != screen_key(after)))
        record["observation"]["history"] = render(entries)
        rewritten += 1
    return rewritten


def _candidates(record: dict) -> list[Candidate]:
    fields = Candidate.__dataclass_fields__
    return [Candidate(**{**{k: v for k, v in c.items() if k in fields}, "bbox": tuple(c["bbox"])})
            for c in record["observation"]["candidates"]]


def _action(d: dict) -> Action:
    point = d.get("point")
    return Action(ActionType(d["type"]), candidate=d.get("candidate"),
                  point=tuple(point) if point is not None else None, text=d.get("text"),
                  target=d.get("target"))
