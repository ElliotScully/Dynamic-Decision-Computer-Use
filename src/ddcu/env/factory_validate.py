"""Check a factory app against the rules in apps/factory/AUTHORING.md."""

from __future__ import annotations

import random
import re
from dataclasses import dataclass, field

from ddcu.env.factory import FACTORY_PREFIX, app_meta
from ddcu.env.factory_oracle import MAX_STEPS, MIN_CANDIDATES, run_oracle
from ddcu.env.miniwob_env import MiniWoBEnv
from ddcu.env.tasks import HELDOUT_TASKS
from ddcu.types import ActionType

PERTURBED_SEEDS = 2  # seeds that also get a run after random actions (apps with recoverable=true)
# Action type -> the skill an app must declare when its oracle uses it.
_ACTION_SKILLS = {ActionType.TYPE: "type", ActionType.SCROLL: "scroll", ActionType.DRAG: "drag"}
_STOPWORDS = frozenset("a an the to and then your it of in on into for with at is as by or".split())
_WORDS = re.compile(r"[a-z0-9]+")
SIMILARITY_WARN = 0.6


@dataclass
class AppReport:
    name: str
    size: str
    seeds: int
    problems: list[str] = field(default_factory=list)  # each makes the app fail
    warnings: list[str] = field(default_factory=list)
    unique_utterances: int = 0
    mean_steps: float = 0.0

    @property
    def passed(self) -> bool:
        return not self.problems


def _screen_signature(obs) -> list:
    return [obs.task, [(c.role, c.text, c.bbox) for c in obs.candidates]]


def _tokens(text: str) -> set[str]:
    return {w for w in _WORDS.findall(text.lower()) if w not in _STOPWORDS}


def _jaccard(a: set[str], b: set[str]) -> float:
    return len(a & b) / len(a | b) if a | b else 0.0


def near_duplicate_warnings(name: str, title: str, utterances: list[str]) -> list[str]:
    """Warn when the app's name, title or an utterance has most of its words in common with a
    held-out benchmark task name (`click-button` ~ "Click the OK button")."""
    warnings = []
    for task in HELDOUT_TASKS:
        task_words = _tokens(task.replace("-", " "))
        for what, text in (("name", name), ("title", title)):
            if _jaccard(_tokens(text.replace("-", " ")), task_words) >= SIMILARITY_WARN:
                warnings.append(f"app {what} {text!r} is close to the held-out task {task!r}; do something different")
        if len(task_words) >= 2:
            close = next((u for u in utterances if _jaccard(_tokens(u), task_words) >= SIMILARITY_WARN), None)
            if close:
                warnings.append(f"utterance {close!r} is close to the held-out task {task!r}")
    return warnings


def validate_app(env: MiniWoBEnv, name: str, seeds: list[int], tokenizer) -> AppReport:
    """Run the oracle on every seed and collect what breaks a rule.

    Problems: bad metadata; the oracle errors, names something that is not a candidate
    or an offered action, or does not earn full reward within MAX_STEPS; a screen has
    fewer than MIN_CANDIDATES candidates; the browser console shows errors; all
    utterances are equal; the same seed gives a different first screen; for apps with
    `recoverable: true`, the oracle fails after 1-2 random actions.
    """
    report = AppReport(name, size="?", seeds=len(seeds))
    task = f"{FACTORY_PREFIX}{name}"
    try:
        meta = app_meta(name)
    except (FileNotFoundError, ValueError) as e:
        report.problems.append(str(e))
        return report
    report.size = meta.size

    utterances, step_counts, first_screen, trivial = [], [], None, 0
    used_skills: set[str] = set()
    for seed in seeds:
        try:
            run = run_oracle(env, task, seed, tokenizer)
        except Exception as e:  # page failed to load, genProblem threw, driver died
            report.problems.append(f"seed {seed}: could not run: {type(e).__name__}: {str(e)[:200]}")
            env.close()
            continue
        if first_screen is None:
            first_screen = _screen_signature(run.steps[0][0]) if run.steps else None
        utterances.append(run.utterance)
        step_counts.append(len(run.steps))
        used_skills |= {_ACTION_SKILLS[d.action.type] for _, d in run.steps if d.action.type in _ACTION_SKILLS}
        problems = list(run.errors)
        if not run.errors and not run.result.success:
            if len(run.steps) >= MAX_STEPS:
                problems.append(f"oracle did not finish within {MAX_STEPS} steps")
            else:
                problems.append(f"oracle ended with reward {run.result.reward}, needs 1.0 "
                                "(harvest keeps only full-reward episodes)")
        if run.min_candidates < MIN_CANDIDATES:
            problems.append(f"a screen has {run.min_candidates} candidates, need at least {MIN_CANDIDATES}")
        problems += [f"console error: {m[:200]}" for m in dict.fromkeys(run.console_errors)]
        report.problems += [f"seed {seed}: {p}" for p in problems]
        trivial += len(run.steps) == 1 and not problems

    report.unique_utterances = len(set(utterances))
    report.mean_steps = sum(step_counts) / len(step_counts) if step_counts else 0.0
    if len(seeds) > 1 and utterances and report.unique_utterances == 1:
        report.problems.append("every seed gives the same utterance (use core.randi/core.sample to vary the task)")
    if trivial:
        report.warnings.append(f"{trivial} of {len(seeds)} seeds solved in one step (too trivial to train on)")
    if missing := used_skills - set(meta.skills):
        report.warnings.append(f"oracle uses {sorted(missing)} but the metadata skills are {list(meta.skills)}")
    report.warnings += near_duplicate_warnings(name, meta.title, utterances)

    if first_screen is not None and not report.problems:
        again = env.reset(task, seeds[0])
        if _screen_signature(again) != first_screen:
            report.problems.append(
                f"seed {seeds[0]} gives a different first screen on a second reset "
                "(something other than the seed changes the page: the clock, a timer or a network load; "
                "draw all randomness from core.randi/randf/sample/shuffle)")
    if meta.recoverable and not report.problems:
        report.problems += _recovery_problems(env, task, name, seeds[:PERTURBED_SEEDS], tokenizer)
    return report


def _recovery_problems(env: MiniWoBEnv, task: str, name: str, seeds: list[int], tokenizer) -> list[str]:
    """After 1-2 random actions the oracle must still reach full reward (the random choices are
    fixed per app and seed, so a failure repeats)."""
    problems = []
    for seed in seeds:
        run = run_oracle(env, task, seed, tokenizer, perturb=random.Random(f"{name}:{seed}"))
        if run.result.success:
            continue
        taken = [f"{a.type.value}" + (f" [{a.candidate}]" if a.candidate is not None else "")
                 + (f' "{a.text}"' if a.text else "") for a in run.perturbation]
        cause = (f"the random action(s) ended the episode with reward {run.result.reward}" if run.ended_by_perturbation
                 else (run.errors[0] if run.errors else f"oracle ended with reward {run.result.reward}"))
        problems.append(f"seed {seed}: not recoverable after random actions {taken}: {cause}. "
                        'Make the oracle fix any state, or set "recoverable": false in the ddcu-app block')
    return problems
