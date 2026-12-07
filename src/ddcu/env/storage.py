"""Observation <-> JSON, and saving them as <name>.png + <name>.json pairs.

Every place that persists observations (samples, S1 screens, teacher sessions)
goes through these functions so they share one format.
"""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path

from PIL import Image

from ddcu.types import Action, ActionType, Candidate, Observation


def observation_to_dict(obs: Observation) -> dict:
    """Everything except the screenshot, as plain JSON types."""
    record = {
        "task": obs.task,
        "step": obs.step,
        "candidates": [_candidate_to_dict(c) for c in obs.candidates],
        "text_options": list(obs.text_options),
        "history": list(obs.history),
    }
    return json.loads(json.dumps(record))  # tuples -> lists, so it compares with loaded JSON


def _candidate_to_dict(c: Candidate) -> dict:
    record = dataclasses.asdict(c)
    # Flags are stored only when set, so records stay short and older ones load.
    for flag in ("scrollable", "draggable", "droppable", "options"):
        if not record[flag]:
            del record[flag]
    return record


def observation_from_dict(record: dict, screenshot: Image.Image) -> Observation:
    return Observation(
        task=record["task"],
        screenshot=screenshot,
        candidates=[Candidate(**{**c, "bbox": tuple(c["bbox"]), "options": tuple(c.get("options", ()))})
                    for c in record["candidates"]],
        text_options=record["text_options"],
        step=record["step"],
        history=record.get("history", []),
    )


def action_to_dict(action: Action) -> dict:
    return json.loads(json.dumps(dataclasses.asdict(action)))


def action_from_dict(record: dict) -> Action:
    point = record.get("point")
    return Action(
        type=ActionType(record["type"]),
        candidate=record.get("candidate"),
        point=tuple(point) if point is not None else None,
        text=record.get("text"),
        target=record.get("target"),
    )


def save_observation(obs: Observation, path_stem: Path, action: Action | None = None) -> None:
    """`action`, if given, is the action taken from this observation (stored as "action")."""
    record = observation_to_dict(obs)
    if action is not None:
        record["action"] = action_to_dict(action)
    obs.screenshot.save(path_stem.with_suffix(".png"))
    path_stem.with_suffix(".json").write_text(json.dumps(record, indent=2))


def load_action(path: Path) -> Action | None:
    """The action stored with <name>.json, or None if it has none."""
    record = json.loads(path.read_text()).get("action")
    return action_from_dict(record) if record is not None else None


def load_observation(path: Path) -> Observation:
    """Read <name>.json (+ the sibling .png) back into an Observation."""
    screenshot = Image.open(path.with_suffix(".png")).convert("RGB")
    return observation_from_dict(json.loads(path.read_text()), screenshot)
