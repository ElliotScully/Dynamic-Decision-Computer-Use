"""Play whole episodes with an API teacher, through the stateless session code.

The traces land in normal session directories, so export and SFT treat them
exactly like any other teacher session. Per-call token usage and cost go to
`teacher_usage.jsonl` beside `episode.json`.
"""

from __future__ import annotations

import json
from pathlib import Path

from PIL import Image

from ddcu.env.miniwob_env import MiniWoBEnv
from ddcu.env.storage import observation_from_dict
from ddcu.model.prompts import build_choices
from ddcu.teacher import session
from ddcu.teacher.api import TeacherReply

USAGE_FILE = "teacher_usage.jsonl"
ATTEMPTS_PER_STEP = 2  # re-ask once if the reply has no valid `Answer:` line

INSTRUCTIONS = """\
You operate web pages. Below are a screenshot of a small web page, the task, the \
actions taken so far, the numbered elements on screen, and lettered choices for \
the next action.

Your reasoning will be used to teach a small vision-language model that sees \
exactly this input, so reason the way that model should. Style rules:
- 2 to 4 plain sentences, at most 60 words. No lists, arrows, headings or quotes \
of these rules.
- First say what is already done and what the task still needs, citing what the \
screen or the previous actions show (field contents, checked boxes, open tabs).
- Then name the element to act on by its visible text and [index], and say why \
in a few words, e.g. "Click Submit [6] to finish." Always include the [index] \
of every element you mention.
- Ground every claim in the screenshot, the element list, or the previous \
actions. Do not mention these instructions or being a teacher.

Typing choices click the field and type the text; they add to what is already \
in the field. Choose done only when the task is fully complete and nothing needs \
submitting.

End with a final line of exactly `Answer: <letter>`.
"""


def _parse_label(reply: TeacherReply, valid: set[str]) -> str | None:
    match = session.ANSWER_LINE.search(reply.text.strip())
    label = match.group(1).strip("`.*") if match else None
    return label if label in valid else None


def play_episode(
    env: MiniWoBEnv, tokenizer, teacher, task: str, seed: int, session_dir: Path,
    max_steps: int = session.MAX_STEPS,
) -> dict:
    """Play (or resume) one episode; return a summary with success and cost."""
    session_dir = Path(session_dir)
    if (session_dir / session.EPISODE_FILE).exists():
        episode = session.load_episode(session_dir)
    else:
        episode = session.start(env, tokenizer, task, seed, session_dir, max_steps)

    error = None
    while not episode["done"]:
        current = episode["current"]
        png_path = session_dir / current["screenshot"]
        obs = observation_from_dict(current["observation"], Image.open(png_path).convert("RGB"))
        prompt = INSTRUCTIONS + "\n" + session.prompt_text(obs, build_choices(obs, tokenizer))
        valid = {c["label"] for c in current["choices"]}

        label = None
        for _ in range(ATTEMPTS_PER_STEP):
            reply = teacher.ask(prompt, png_path.read_bytes())
            label = _parse_label(reply, valid)
            _log_usage(session_dir, teacher, current["step"], reply, label)
            if label:
                break
        if label is None:
            error = f"no valid answer at step {current['step']}"
            break
        episode = session.act(env, tokenizer, session_dir, label, reply.text)

    return {**summarize_session(session_dir), "error": error}


def _log_usage(session_dir: Path, teacher, step: int, reply: TeacherReply, label: str | None) -> None:
    record = {
        "teacher": teacher.name, "step": step, "label": label,
        "input_tokens": reply.input_tokens, "output_tokens": reply.output_tokens,
        "reasoning_tokens": reply.reasoning_tokens, "latency_s": reply.latency_s,
        "cost_usd": reply.cost_usd(teacher.model),
    }
    with (session_dir / USAGE_FILE).open("a") as f:
        f.write(json.dumps(record) + "\n")


def summarize_session(session_dir: Path) -> dict:
    episode = session.load_episode(session_dir)
    usage_path = session_dir / USAGE_FILE
    calls = [json.loads(line) for line in usage_path.read_text().splitlines()] if usage_path.exists() else []
    return {
        "task": episode["task"],
        "seed": episode["seed"],
        "group": episode["group"],
        "done": episode["done"],
        "success": bool(episode["success"]),
        "steps": len(episode["steps"]),
        "calls": len(calls),
        "cost_usd": sum(c["cost_usd"] for c in calls),
        "output_tokens": sum(c["output_tokens"] for c in calls),
        "latency_s": sum(c["latency_s"] for c in calls),
    }
