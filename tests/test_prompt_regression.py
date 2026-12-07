"""Choices, prompt text and observation JSON must not change within a PROMPT_VERSION.

Teacher traces and fine-tuned models depend on them. The fixture holds a digest
per saved observation, finished teacher session (of the current version) and
fresh task reset, recorded for `PROMPT_VERSION`. A deliberate format change
bumps `ddcu.model.prompts.PROMPT_VERSION` and regenerates the fixture:

    CUDA_VISIBLE_DEVICES= uv run python tests/test_prompt_regression.py
"""

import hashlib
import json
from pathlib import Path

import pytest
from PIL import Image

from ddcu.env.storage import (
    action_to_dict,
    load_observation,
    observation_from_dict,
    observation_to_dict,
)
from ddcu.env.tasks import NON_REPLAYABLE_TASKS, TASK_GROUPS
from ddcu.model.prompts import (
    PROMPT_VERSION,
    build_choices,
    decide_messages,
    reason_messages,
)
from ddcu.teacher import session

FIXTURE = Path(__file__).parent / "fixtures" / "prompt_digests.json"
SAVED_GLOBS = ["data/samples/*.json", "data/screens/train/*.json"]
SESSIONS_GLOBS = ["data/teacher/sessions/*/episode.json", "data/teacher/sessions_v2/*/episode.json"]
RESET_SEEDS = range(2)


def digest(obs, tokenizer) -> str:
    choices = build_choices(obs, tokenizer)
    record = {
        "observation": observation_to_dict(obs),
        "choices": [[c.label, c.description, action_to_dict(c.action)] for c in choices],
        "reason": reason_messages(obs, choices)[0]["content"][1]["text"],
        "decide": decide_messages(obs, choices)[0]["content"][1]["text"],
    }
    return hashlib.sha256(json.dumps(record, sort_keys=True).encode()).hexdigest()


def saved_digests(tokenizer) -> dict[str, str]:
    """Keyed by a hash of the saved JSON, not its path: re-collecting data reuses
    file names with new content, which must count as new entries, not changes."""
    paths = sorted(p for pattern in SAVED_GLOBS for p in Path().glob(pattern))
    return {
        hashlib.sha256(p.read_bytes()).hexdigest()[:20]: digest(load_observation(p), tokenizer)
        for p in paths
    }


def session_digest(path: Path, tokenizer) -> str | None:
    """One digest over every recorded step of a finished session, None if
    unfinished or recorded with another prompt version.

    Also checks the rebuilt choices against the ones the teacher saw.
    """
    episode = json.loads(path.read_text())
    if not episode["done"] or episode.get("prompt_version", 1) != PROMPT_VERSION:
        return None
    blank = Image.new("RGB", (160, 210))
    parts = []
    for step in episode["steps"]:
        obs = observation_from_dict(step["observation"], blank)
        choices = build_choices(obs, tokenizer)
        assert session.choices_summary(choices) == step["choices"], f"{path} step {step['step']}"
        parts.append(digest(obs, tokenizer))
    return hashlib.sha256("".join(parts).encode()).hexdigest()


def session_digests(tokenizer) -> dict[str, str]:
    paths = sorted(p for pattern in SESSIONS_GLOBS for p in Path().glob(pattern))
    digests = {str(p): session_digest(p, tokenizer) for p in paths}
    return {k: v for k, v in digests.items() if v is not None}


def reset_digests(tokenizer) -> dict[str, str]:
    from ddcu.env.miniwob_env import MiniWoBEnv

    digests = {}
    with MiniWoBEnv() as env:
        for task in sorted(set(TASK_GROUPS) - NON_REPLAYABLE_TASKS):
            for seed in RESET_SEEDS:
                digests[f"reset:{task}:{seed}"] = digest(env.reset(task, seed), tokenizer)
    return digests


@pytest.fixture(scope="module")
def tokenizer():
    return session.load_tokenizer()


@pytest.fixture(scope="module")
def expected():
    return json.loads(FIXTURE.read_text())


def _compare(expected: dict, actual: dict) -> None:
    # Data files may come and go; compare those present in both.
    shared = expected.keys() & actual.keys()
    if not shared:
        pytest.skip("no entries shared with the fixture")
    changed = sorted(k for k in shared if expected[k] != actual[k])
    assert not changed, (
        f"{len(changed)} screens changed, e.g. {changed[:5]}. If intended, bump "
        "PROMPT_VERSION and regenerate the fixture (see this module's docstring)."
    )


def test_fixture_matches_prompt_version(expected):
    assert expected["prompt_version"] == PROMPT_VERSION, "regenerate the fixture for the new PROMPT_VERSION"


def test_saved_observations_unchanged(tokenizer, expected):
    _compare(expected["saved"], saved_digests(tokenizer))


def test_teacher_sessions_unchanged(tokenizer, expected):
    # Sessions only grow until done, so check the finished ones from the fixture.
    actual = {}
    for key in expected["sessions"]:
        if Path(key).exists():
            actual[key] = session_digest(Path(key), tokenizer)
    _compare(expected["sessions"], actual)


def test_fresh_resets_unchanged(tokenizer, expected):
    pytest.importorskip("selenium")
    _compare(expected["resets"], reset_digests(tokenizer))


if __name__ == "__main__":
    tok = session.load_tokenizer()
    FIXTURE.parent.mkdir(exist_ok=True)
    FIXTURE.write_text(json.dumps({
        "prompt_version": PROMPT_VERSION,
        "saved": saved_digests(tok),
        "sessions": session_digests(tok),
        "resets": reset_digests(tok),
    }, indent=1, sort_keys=True))
    print(f"wrote {FIXTURE}")
