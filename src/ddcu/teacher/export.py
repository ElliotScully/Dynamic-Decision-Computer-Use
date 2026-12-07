"""Turn finished teacher sessions into step-level SFT records.

One record per step of a successful episode, minus steps whose action left the
screen unchanged (wasted clicks that should not become targets). `reason_sft_messages` and
`decide_sft_messages` rebuild the model's own prompts from a record (via
`ddcu.model.prompts`) and append the teacher's answer as the assistant turn.
"""

from __future__ import annotations

import json
from collections.abc import Iterable
from pathlib import Path

from PIL import Image

from ddcu.model.prompts import ANSWER_PREFIX, Choice, build_choices, decide_messages, reason_messages
from ddcu.teacher.session import EPISODE_FILE, SESSIONS_DIR
from ddcu.env.storage import observation_from_dict
from ddcu.types import Observation

TRACES_PATH = Path("data/teacher/traces.jsonl")


def session_records(session_dir: Path, source: str = "teacher") -> list[dict]:
    """Step records of one finished session (empty if unfinished).

    `source` tells teacher traces ("teacher") from our own rollouts ("self").
    """
    session_dir = Path(session_dir)
    episode = json.loads((session_dir / EPISODE_FILE).read_text())
    if not episode["done"]:
        return []
    steps = episode["steps"]
    # A step that left the screen unchanged taught nothing, except right before a DONE: the
    # final click of a factory episode often only fires the (deferred) success reward.
    kept = [step for step, after in zip(steps, steps[1:] + [None])
            if after is None or after["action"]["type"] == "done"
            or not _same_screen(session_dir, step, after)]
    return [
        {
            "task": episode["task"],
            "group": episode["group"],
            "seed": episode["seed"],
            "step": step["step"],
            "screenshot": str(session_dir / step["screenshot"]),
            "observation": step["observation"],
            "choices": step["choices"],
            "label": step["label"],
            "action": step["action"],
            "reasoning": step["reasoning"],
            "success": episode["success"],
            "reward": episode["reward"],
            "source": source,
        }
        for step in kept
    ]


def _same_screen(session_dir: Path, step: dict, after: dict) -> bool:
    # History and step number always advance, so compare only the screen itself.
    screen = lambda s: (s["observation"]["candidates"], s["observation"]["text_options"])  # noqa: E731
    if screen(step) != screen(after):
        return False
    before_png, after_png = (Image.open(session_dir / s["screenshot"]) for s in (step, after))
    return before_png.tobytes() == after_png.tobytes()


def collect(sessions_dir: Path = SESSIONS_DIR, only_success: bool = True, source: str = "teacher") -> list[dict]:
    records = []
    for episode_file in sorted(Path(sessions_dir).glob(f"*/{EPISODE_FILE}")):
        for record in session_records(episode_file.parent, source):
            if record["success"] or not only_success:
                records.append(record)
    return records


def write_jsonl(records: Iterable[dict], path: Path = TRACES_PATH) -> int:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with path.open("w") as f:
        for record in records:
            f.write(json.dumps(record) + "\n")
            count += 1
    return count


# --- SFT views ---------------------------------------------------------------

def record_observation(record: dict) -> Observation:
    """The record's observation; with a `previous_screenshot` path, that screen too."""
    screenshot = Image.open(record["screenshot"]).convert("RGB")
    obs = observation_from_dict(record["observation"], screenshot)
    if record.get("previous_screenshot"):
        obs.previous_screenshot = Image.open(record["previous_screenshot"]).convert("RGB")
    return obs


def record_choices(record: dict, obs: Observation, tokenizer) -> list[Choice]:
    """Rebuild the choices and check they still match what the teacher saw."""
    choices = build_choices(obs, tokenizer)
    rebuilt = [{"label": c.label, "description": c.description} for c in choices]
    if rebuilt != record["choices"]:
        raise ValueError(
            f"{record['task']} seed {record['seed']} step {record['step']}: "
            "choices changed since the trace was recorded"
        )
    return choices


def _with_answer(messages: list[dict], text: str) -> list[dict]:
    """Replace or add the assistant turn so it holds the full target text."""
    user = [m for m in messages if m["role"] != "assistant"]
    return user + [{"role": "assistant", "content": [{"type": "text", "text": text}]}]


def reason_sft_messages(record: dict, tokenizer) -> list[dict]:
    """Reason prompt; target = teacher reasoning + `Answer: <label>`."""
    obs = record_observation(record)
    messages = reason_messages(obs, record_choices(record, obs, tokenizer))
    return _with_answer(messages, f"{record['reasoning']}\n{ANSWER_PREFIX} {record['label']}")


def decide_sft_messages(record: dict, tokenizer) -> list[dict]:
    """Decide prompt; target = `Answer: <label>` (the label token is the readout)."""
    obs = record_observation(record)
    messages = decide_messages(obs, record_choices(record, obs, tokenizer))
    return _with_answer(messages, f"{ANSWER_PREFIX} {record['label']}")
