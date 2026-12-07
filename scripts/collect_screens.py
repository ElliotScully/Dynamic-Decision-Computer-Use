"""Collect MiniWoB observations for S1 (screen-tokenizer distillation).

Rolls out RandomPolicy, mixed with random TYPE actions, on the training tasks and
saves every non-terminal step as <task>_<seed>_<step>.png/.json (the
data/samples format from dump_samples.py) plus the action taken from it ("action"
in the JSON). Episodes are saved in full, so steps k and k+1 of one <task>_<seed>
are a consecutive pair (delta encoding, S2 world model) linked by step k's action.

Seeds stay below 1000 (the eval seeds): train uses [0, 900), val [900, 1000).

    uv run python scripts/collect_screens.py --split train --per-task 80
    uv run python scripts/collect_screens.py --split val --per-task 12
"""

import argparse
import random
import time
from pathlib import Path

from ddcu.env.miniwob_env import MiniWoBEnv
from ddcu.env.storage import save_observation
from ddcu.env.tasks import TRAIN_TASKS
from ddcu.eval.scripted import RandomPolicy
from ddcu.types import Action, ActionType, Observation

SEED_RANGES = {"train": range(0, 900), "val": range(900, 1000)}


def random_action(obs: Observation, policy: RandomPolicy, rng: random.Random, type_prob: float) -> Action:
    """A random click, or with `type_prob` a random text option typed into a random field."""
    editable = [c for c in obs.candidates if c.editable]
    if editable and obs.text_options and rng.random() < type_prob:
        return Action(ActionType.TYPE, candidate=rng.choice(editable).index, text=rng.choice(obs.text_options))
    return policy.act(obs).action


def collect_task(env, task, seeds, per_task, max_steps, out, policy, rng, type_prob) -> int:
    count = 0
    for seed in seeds:
        if count >= per_task:
            break
        try:
            obs = env.reset(task, seed)
            for _ in range(max_steps):
                action = random_action(obs, policy, rng, type_prob)
                save_observation(obs, out / f"{task}_{seed}_{obs.step}", action)
                count += 1
                if action.type == ActionType.DONE:
                    break
                obs, _, terminated, _, _ = env.step(action)
                if terminated:
                    break
        except Exception as exc:  # a flaky browser step should not end a long collection
            print(f"  {task} seed {seed}: {type(exc).__name__}: {exc}")
    return count


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=list(SEED_RANGES), required=True)
    parser.add_argument("--per-task", type=int, default=80, help="observations per task")
    parser.add_argument("--max-steps", type=int, default=5)
    parser.add_argument("--type-prob", type=float, default=0.3)
    parser.add_argument("--tasks", nargs="*", default=TRAIN_TASKS)
    parser.add_argument("--out", type=Path, default=Path("data/screens"))
    args = parser.parse_args()

    out = args.out / args.split
    out.mkdir(parents=True, exist_ok=True)
    seed_offset = SEED_RANGES[args.split].start
    policy = RandomPolicy(seed=seed_offset)
    rng = random.Random(seed_offset)
    total, start = 0, time.perf_counter()
    with MiniWoBEnv() as env:
        for task in args.tasks:
            n = collect_task(env, task, SEED_RANGES[args.split], args.per_task, args.max_steps, out, policy, rng, args.type_prob)
            total += n
            print(f"{task}: {n} observations ({time.perf_counter() - start:.0f}s elapsed)", flush=True)
    print(f"wrote {total} observations to {out} in {time.perf_counter() - start:.0f}s")


if __name__ == "__main__":
    main()
