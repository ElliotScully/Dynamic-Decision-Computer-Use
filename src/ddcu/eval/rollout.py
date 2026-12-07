"""Run policies on environments and summarize the results."""

from __future__ import annotations

import dataclasses
import json
import threading
from collections import defaultdict
from collections.abc import Callable, Iterable, Mapping
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import mean

from ddcu.env.miniwob_env import MiniWoBEnv
from ddcu.env.tasks import HELDOUT_TASKS, TASK_GROUPS
from ddcu.types import ActionType, Decision, EpisodeResult, Observation, Policy


def run_episode(
    env: MiniWoBEnv, policy: Policy, task: str, seed: int, max_steps: int, must_stop: bool = False
) -> EpisodeResult:
    """Roll out one episode. It ends when the task terminates, the policy
    answers DONE, or `max_steps` actions have been taken.

    Success means miniwob's raw reward is 1 (full credit, ignoring time). With `must_stop`
    (factory tasks only), solving the task does not end the episode: the policy has to answer
    DONE on the success screen, as on a real app, and a failed end (reward <= 0) ends it at once.
    """
    obs = env.reset(task, seed, defer_end=must_stop)
    policy.reset()
    decisions = []
    reward = 0.0
    for _ in range(max_steps):
        decision = policy.act(obs)
        decisions.append(decision)
        obs, reward, terminated, truncated, _ = env.step(decision.action)
        stopped = decision.action.type == ActionType.DONE
        if must_stop and (pending := env.pending_reward()) is not None and (stopped or pending <= 0):
            obs, reward, terminated = env.finish_episode()
        if terminated or truncated or stopped:
            break
    return EpisodeResult(
        task_name=task, seed=seed, reward=reward, success=reward >= 1.0, decisions=decisions
    )


class SharedModelPolicy:
    """Lets several browser threads share one model: one `act` runs at a time, so the GPU sees
    one request at a time while the other threads load pages and perform actions."""

    def __init__(self, policy: Policy, lock: threading.Lock):
        self.policy = policy
        self._lock = lock

    def reset(self) -> None:
        self.policy.reset()

    def act(self, obs: Observation) -> Decision:
        with self._lock:
            return self.policy.act(obs)


def run_suite(
    make_env: Callable[[], MiniWoBEnv],
    make_policy: Callable[[], Policy],
    tasks: Iterable[str],
    seeds: Iterable[int],
    max_steps: int,
    groups: Mapping[str, str] = TASK_GROUPS,
    workers: int = 1,
    must_stop: bool = False,
) -> tuple[list[EpisodeResult], dict, list[Policy]]:
    """Run every task for every seed. Up to `workers` tasks run at once, each worker with its
    own browser and policy (a task's seeds stay on one browser, which is reused). Returns the
    results in task-major order, the summary and the policies, for their logs. `must_stop`: see
    `run_episode`."""
    seeds = list(seeds)
    lock, local = threading.Lock(), threading.local()
    envs: list[MiniWoBEnv] = []
    policies: list[Policy] = []

    def run_task(task: str) -> list[EpisodeResult]:
        if not hasattr(local, "env"):
            local.env, local.policy = make_env(), make_policy()
            with lock:
                envs.append(local.env)
                policies.append(local.policy)
        policy = SharedModelPolicy(local.policy, lock) if workers > 1 else local.policy
        return [run_episode(local.env, policy, task, seed, max_steps, must_stop) for seed in seeds]

    try:
        with ThreadPoolExecutor(max(workers, 1)) as pool:
            results = [r for task_results in pool.map(run_task, list(tasks)) for r in task_results]
    finally:
        for env in envs:
            env.close()
    return results, summarize(results, groups), policies


def summarize(
    results: list[EpisodeResult], groups: Mapping[str, str] = TASK_GROUPS
) -> dict:
    """Success overall, per group and per split (train / heldout tasks), plus
    per-episode cost and routing stats.

    `groups` maps task name -> group name; tasks missing from it count as "other".
    """
    by_group, by_split = defaultdict(list), defaultdict(list)
    for r in results:
        by_group[groups.get(r.task_name, "other")].append(r.success)
        by_split["heldout" if r.task_name in HELDOUT_TASKS else "train"].append(r.success)
    decisions = [d for r in results for d in r.decisions]
    return {
        "episodes": len(results),
        "success_rate": mean(r.success for r in results),
        "success_rate_by_group": {g: mean(s) for g, s in sorted(by_group.items())},
        "success_rate_by_split": {k: mean(s) for k, s in sorted(by_split.items())},
        "mean_steps": mean(len(r.decisions) for r in results),
        "mean_tokens_generated": mean(
            sum(d.tokens_generated for d in r.decisions) for r in results
        ),
        "mean_latency_s": mean(sum(d.latency_s for d in r.decisions) for r in results),
        "decide_fraction": _fraction(d.path == "decide" for d in decisions),
        "reason_fraction": _fraction(d.path == "reason" for d in decisions),
    }


def _fraction(flags: Iterable[bool]) -> float:
    flags = list(flags)
    return sum(flags) / len(flags) if flags else 0.0


def write_results_jsonl(results: Iterable[EpisodeResult], path: str | Path) -> None:
    """One JSON object per episode, decisions included."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        for r in results:
            f.write(json.dumps(dataclasses.asdict(r)) + "\n")
