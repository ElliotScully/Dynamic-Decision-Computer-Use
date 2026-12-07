"""Mind2Web step metrics, approximated for our action space.

- Element accuracy: the predicted action targets the gold candidate. Each converted step
  offers exactly one positive among ~30 candidates (see ddcu.data.mind2web), so this is
  accuracy given the positive is offered, like MindAct's multi-choice stage after ranking.
- Operation F1: token F1 between the predicted and gold operation strings, `CLICK` or
  `TYPE <value>`, ignoring the element. Gold SELECT steps are TYPE steps here.
  Predictions outside CLICK/TYPE (done, scroll, keys) give their type name.
- Step success: right element and an exactly matching operation.
Averages are over steps (micro), not per task first.
With ranked candidates (`scripts/eval_mind2web.py --candidates ranked`), a ranker picks the
top k of the window's elements instead, the positive can be missing (then the element is
wrong), and any Mind2Web positive among them counts as the right element.

Screenshot-only protocol (SeeClick, arXiv 2401.10935; also ShowUI, UI-TARS), used by
`scripts/eval_mind2web.py --protocol screenshot`: the model sees only the screenshot, the
task and the previous actions, and answers an operation, a click point and a value.
- Element accuracy: the point lies inside the gold element's box.
- Operation F1: token F1 of `CLICK` / `TYPE <value>` / `SELECT <value>` (value lowercased,
  as in SeeClick's mind2web_test.py). Gold HOVER/ENTER count as CLICK, like SeeClick.
- Step success: element hit and operation F1 == 1.
"""

from __future__ import annotations

import json
import re
from collections import Counter

from ddcu.data.grounding import parse_point
from ddcu.types import Action, ActionType

SCREENSHOT_OPS = ("CLICK", "TYPE", "SELECT")
SCREENSHOT_HISTORY = 4  # previous actions shown, as in SeeClick
SCREENSHOT_PROMPT = (
    "You are operating a web browser. Task: {task}\n"
    "Previous actions:\n{history}\n"
    "What is the next action on this screenshot? Answer only with JSON: "
    '{{"action": "CLICK" or "TYPE" or "SELECT", "point_2d": [x, y], "value": "text to type or option to select, '
    'empty for CLICK"}}'
)


def op_string(action: Action) -> str:
    if action.type == ActionType.TYPE:
        return f"TYPE {action.text}"
    return action.type.name


def token_f1(pred: str, gold: str) -> float:
    pred_tokens, gold_tokens = pred.lower().split(), gold.lower().split()
    common = sum((Counter(pred_tokens) & Counter(gold_tokens)).values())
    if common == 0:
        return 0.0
    precision, recall = common / len(pred_tokens), common / len(gold_tokens)
    return 2 * precision * recall / (precision + recall)


def score_step(pred: Action, gold: Action, positives: set[int] | None = None) -> dict:
    """`positives`: candidate indices that count as the right element (default gold.candidate),
    e.g. every Mind2Web positive among ranked candidates, as in MindAct."""
    targets = positives if positives is not None else {gold.candidate}
    element = pred.type in (ActionType.CLICK, ActionType.TYPE) and pred.candidate in targets
    op_f1 = token_f1(op_string(pred), op_string(gold))
    return {"element": element, "op_f1": op_f1, "step_success": element and op_string(pred) == op_string(gold)}


# --- screenshot-only protocol ------------------------------------------------

def screenshot_prompt(task: str, history: list[str]) -> str:
    """SCREENSHOT_PROMPT with the last SCREENSHOT_HISTORY action reprs (or "None")."""
    recent = history[-SCREENSHOT_HISTORY:]
    lines = "\n".join(f"{len(history) - len(recent) + i + 1}. {h}" for i, h in enumerate(recent)) or "None"
    return SCREENSHOT_PROMPT.format(task=task, history=lines)


def parse_screenshot_action(text: str, size: tuple[int, int]) -> tuple[str | None, tuple[float, float] | None, str]:
    """(operation, point in pixels of an image of `size`, value) from a model answer.

    Reads the first JSON object if it parses, else falls back to regexes; an operation
    outside SCREENSHOT_OPS is kept as written so it scores as a wrong operation."""
    op, value = None, ""
    match = re.search(r"\{.*\}", text, re.DOTALL)
    data = None
    if match:
        try:
            data = json.loads(match.group(0))
        except json.JSONDecodeError:
            pass
    if isinstance(data, dict):
        op = str(data.get("action", "")).strip().upper() or None
        value = str(data.get("value") or "").strip()
    else:
        if m := re.search(r'"action"\s*:\s*"([^"]*)"', text):
            op = m.group(1).strip().upper() or None
        if m := re.search(r'"value"\s*:\s*"([^"]*)"', text):
            value = m.group(1).strip()
    return op, parse_point(text, size), value


def screenshot_op_string(op: str | None, value: str) -> str:
    op = "CLICK" if op in ("HOVER", "ENTER") else (op or "NONE")
    return f"{op} {value.lower()}" if op in ("TYPE", "SELECT") else op


def score_screenshot_step(op: str | None, point, value: str, gold_op: str, gold_value: str, gold_bbox) -> dict:
    element = point is not None and gold_bbox[0] <= point[0] <= gold_bbox[2] and gold_bbox[1] <= point[1] <= gold_bbox[3]
    op_f1 = token_f1(screenshot_op_string(op, value), screenshot_op_string(gold_op, gold_value))
    return {"element": element, "op_f1": op_f1, "step_success": element and op_f1 == 1.0}
