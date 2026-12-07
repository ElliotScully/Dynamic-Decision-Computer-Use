"""Dump MiniWoB observations from RandomPolicy rollouts for offline testing.

Writes data/samples/<task>_<seed>_<step>.png and a matching .json with the
task text, candidates and text_options.

    uv run python scripts/dump_samples.py [--seeds 2] [--max-steps 3] [task ...]
"""

import argparse
from pathlib import Path

from ddcu.env.miniwob_env import MiniWoBEnv
from ddcu.env.storage import save_observation
from ddcu.eval.scripted import RandomPolicy

# A spread of layouts: plain clicks, checkboxes, text fields, long lists.
DEFAULT_TASKS = [
    "click-button",
    "click-link",
    "click-tab",
    "click-checkboxes",
    "login-user",
    "enter-text",
    "email-inbox-noscroll",
    "search-engine",
    "social-media",
]



def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("tasks", nargs="*", default=DEFAULT_TASKS)
    parser.add_argument("--seeds", type=int, default=2)
    parser.add_argument("--max-steps", type=int, default=3)
    parser.add_argument("--out", type=Path, default=Path("data/samples"))
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    policy = RandomPolicy(seed=0)
    count = 0
    with MiniWoBEnv() as env:
        for task in args.tasks:
            for seed in range(args.seeds):
                obs = env.reset(task, seed)
                policy.reset()
                for _ in range(args.max_steps):
                    save_observation(obs, args.out / f"{task}_{seed}_{obs.step}")
                    count += 1
                    obs, _, terminated, _, _ = env.step(policy.act(obs).action)
                    if terminated:
                        break
    print(f"wrote {count} samples to {args.out}")


if __name__ == "__main__":
    main()
