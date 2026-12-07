"""Stateless teacher sessions: a teacher plays one MiniWoB episode one step per command.

Nothing stays alive between commands. MiniWoB is deterministic given the task,
the seed and the actions taken, so every command resets the task with the seed,
replays the recorded actions, checks that each replayed observation matches the
recorded one, and then applies or shows the next step.

A session directory holds `episode.json` plus, for every step the teacher saw,
`step_NNN.png` (the exact screenshot the model gets) and `step_NNN.md` (the
model's reason prompt text plus reply instructions for the teacher).
"""

from __future__ import annotations

import json
import re
from pathlib import Path

from transformers import AutoTokenizer

from ddcu.env.miniwob_env import MiniWoBEnv

# action_to_dict / action_from_dict are re-exported for ddcu.train.traces.
from ddcu.env.storage import action_from_dict, action_to_dict, observation_to_dict
from ddcu.env.tasks import TASK_GROUPS
from ddcu.model.backbone import BackboneConfig
from ddcu.model.prompts import (
    ANSWER_PREFIX,
    PROMPT_VERSION,
    Choice,
    build_choices,
    reason_messages,
)
from ddcu.types import ActionType, Observation

SESSIONS_DIR = Path("data/teacher/sessions")
EPISODE_FILE = "episode.json"
MAX_STEPS = 10  # same default as scripts/run_baseline.py
SESSION_CLI = "uv run scripts/teacher_session.py"


class ReplayError(RuntimeError):
    """Replaying the recorded actions did not reproduce the recorded screens."""


def load_tokenizer():
    """Only the tokenizer: enough for `build_choices`, no model or GPU."""
    return AutoTokenizer.from_pretrained(BackboneConfig.model_id)


def default_session_dir(task: str, seed: int) -> Path:
    return SESSIONS_DIR / f"{task}_{seed}"


# --- (de)serialization -------------------------------------------------------

def choices_summary(choices: list[Choice]) -> list[dict]:
    return [{"label": c.label, "description": c.description} for c in choices]


def load_episode(session_dir: Path) -> dict:
    path = Path(session_dir) / EPISODE_FILE
    if not path.exists():
        raise FileNotFoundError(f"no session at {session_dir} (run `start` first)")
    return json.loads(path.read_text())


def _save_episode(session_dir: Path, episode: dict) -> None:
    (Path(session_dir) / EPISODE_FILE).write_text(json.dumps(episode, indent=2))


# --- core --------------------------------------------------------------------

def replay(env: MiniWoBEnv, episode: dict) -> Observation:
    """Reset and re-apply the recorded actions; return the current observation.

    Raises ReplayError if any replayed observation differs from the recorded one.
    """
    obs = env.reset(episode["task"], episode["seed"])
    for record in episode["steps"]:
        _check_same(obs, record["observation"], record["step"])
        obs, _, terminated, truncated, _ = env.step(action_from_dict(record["action"]))
        if terminated or truncated:
            raise ReplayError(f"episode ended early while replaying step {record['step']}")
    if episode["current"] is not None:
        _check_same(obs, episode["current"]["observation"], episode["current"]["step"])
    return obs


def _check_same(obs: Observation, recorded: dict, step: int) -> None:
    if observation_to_dict(obs) != recorded:
        raise ReplayError(
            f"replay diverged at step {step}: the screen's elements differ from the recording"
        )


def start(env: MiniWoBEnv, tokenizer, task: str, seed: int, session_dir: Path,
          max_steps: int = MAX_STEPS) -> dict:
    session_dir = Path(session_dir)
    if (session_dir / EPISODE_FILE).exists():
        raise FileExistsError(f"session already exists at {session_dir}; use `status`")
    session_dir.mkdir(parents=True, exist_ok=True)
    obs = env.reset(task, seed)
    episode = {
        "task": task,
        "seed": seed,
        "group": TASK_GROUPS.get(task, "other"),
        "prompt_version": PROMPT_VERSION,
        "max_steps": max_steps,
        "steps": [],
        "current": _write_step(session_dir, obs, build_choices(obs, tokenizer)),
        "done": False,
        "end_reason": None,
        "reward": None,
        "success": None,
    }
    _save_episode(session_dir, episode)
    return episode


def act(env: MiniWoBEnv, tokenizer, session_dir: Path, label: str, reasoning: str) -> dict:
    """Apply the teacher's choice for the current step and record it."""
    session_dir = Path(session_dir)
    episode = load_episode(session_dir)
    if episode["done"]:
        raise ValueError(f"episode already finished ({episode['end_reason']})")
    current = episode["current"]
    by_label = {c["label"]: c for c in current["choices"]}
    label = label.strip()
    if label not in by_label:
        raise ValueError(f"unknown label {label!r}; valid labels: {', '.join(by_label)}")
    reasoning = clean_reasoning(reasoning, label)

    obs = replay(env, episode)
    choices = build_choices(obs, tokenizer)
    if choices_summary(choices) != current["choices"]:
        raise ReplayError(f"replay diverged at step {current['step']}: choices differ")
    choice = next(c for c in choices if c.label == label)

    obs, reward, terminated, truncated, _ = env.step(choice.action)
    episode["steps"].append(
        {**current, "label": label, "action": action_to_dict(choice.action), "reasoning": reasoning}
    )

    end_reason = None
    if terminated or truncated:
        end_reason = "terminated" if terminated else "truncated"
    elif choice.action.type == ActionType.DONE:
        end_reason = "done"
    elif len(episode["steps"]) >= episode["max_steps"]:
        end_reason = "max_steps"

    if end_reason is None:
        episode["current"] = _write_step(session_dir, obs, build_choices(obs, tokenizer))
    else:
        # Same success rule as ddcu.eval.rollout.run_episode.
        episode.update(current=None, done=True, end_reason=end_reason,
                       reward=reward, success=reward >= 1.0)
    _save_episode(session_dir, episode)
    return episode


ANSWER_LINE = re.compile(rf"\n?\s*{re.escape(ANSWER_PREFIX)}\s*(\S+)\s*$")


def clean_reasoning(reasoning: str, label: str) -> str:
    """Drop a trailing `Answer: X` line (the export adds it) and check it agrees."""
    reasoning = reasoning.strip()
    match = ANSWER_LINE.search(reasoning)
    if match:
        if match.group(1).strip("`.") != label:
            raise ValueError(f"reasoning ends with {match.group(0).strip()!r} but --label is {label}")
        reasoning = reasoning[: match.start()].rstrip()
    if not reasoning:
        raise ValueError("reasoning is empty")
    return reasoning


# --- step files --------------------------------------------------------------

def _write_step(session_dir: Path, obs: Observation, choices: list[Choice]) -> dict:
    """Write step_NNN.png/.md for the step the teacher has to answer next."""
    name = f"step_{obs.step:03d}"
    obs.screenshot.save(session_dir / f"{name}.png")
    (session_dir / f"{name}.md").write_text(_step_markdown(session_dir, obs, choices, name))
    return {
        "step": obs.step,
        "screenshot": f"{name}.png",
        "observation": observation_to_dict(obs),
        "choices": choices_summary(choices),
    }


def prompt_text(obs: Observation, choices: list[Choice]) -> str:
    """The text part of the model's reason prompt, verbatim."""
    return reason_messages(obs, choices)[0]["content"][1]["text"]


def _step_markdown(session_dir: Path, obs: Observation, choices: list[Choice], name: str) -> str:
    return f"""# Step {obs.step}

Screenshot: `{session_dir / name}.png` (open it with the Read tool before deciding).

## What the model sees (besides the screenshot)

```text
{prompt_text(obs, choices)}
```

## Your reply

Write concise step-by-step reasoning grounded in the screenshot and the element
list, then pick one label. Do not add the `{ANSWER_PREFIX}` line; it is added for you.

```bash
{SESSION_CLI} act --session-dir {session_dir} --label <LABEL> --reasoning-file - <<'EOF'
<your reasoning>
EOF
```
"""


def describe(session_dir: Path, episode: dict) -> str:
    """Short human-readable state, printed by the CLI after every command."""
    head = f"{episode['task']} seed={episode['seed']} steps_taken={len(episode['steps'])}"
    if episode["done"]:
        return (f"{head}\nEPISODE FINISHED ({episode['end_reason']}): "
                f"reward={episode['reward']:.3f} success={episode['success']}")
    name = Path(session_dir) / Path(episode["current"]["screenshot"]).stem
    return f"{head}\nnext step {episode['current']['step']}:\n  {name}.png\n  {name}.md"
