"""Harvest gold SFT traces from the app factory by rolling out each app's oracle.

    uv run scripts/harvest_factory.py --seeds 20                     # seeds 100..119 of every train app
    uv run scripts/harvest_factory.py --apps account-settings --seeds 5 --seed-start 200
    uv run scripts/harvest_factory.py --split heldout --seeds 5      # held-out apps, for evaluation only

Every episode is saved under data/factory/sessions/<app>_<seed>/ (existing ones are
skipped, so reruns resume), then the successful ones are exported to
data/factory/traces_<split>.jsonl in the self/teacher record format, with
`source: "factory"` and `group: "factory"`. Oracle steps have no reasoning
(`reasoning: ""`), so the records train the decide path only. When the oracle gives
`step_text` / `expect` (a subgoal "do" / "expect", see `ddcu.model.planner`), they are
stored on the record under those keys; records without them simply lack the keys.

The page's end is deferred, so a solved episode also gets a last DONE step on the success
screen (`run_oracle`, `step_text` "the task is complete; stop"): the model learns to stop
instead of acting on after the task is done.

With `--late-perturb`, each episode first runs the oracle once to count its steps, then reruns
the seed with 1-2 random actions taken one or two steps before the oracle's last action (the
commit, usually); only the second run is saved (sessions <app>_<seed>_late). The oracle's
recovery from that state teaches checking the page before committing, which clean traces never
show. Only apps marked recoverable are used.

Apps are split into train and held-out by a fixed hash of the app name
(`ddcu.env.factory.is_heldout_app`); only apps in `--split` are harvested. Seeds
must stay below 1000 (evaluation uses 1000+). CPU only: headless Chrome, no model.
Run `scripts/validate_apps.py` first; apps whose oracle fails are reported here too.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from collections import Counter
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")  # CPU only: the local GPU drives the display

FACTORY_DATA_DIR = Path("data/factory")
TRAIN_SEED_LIMIT = 1000
HINT_KEYS = ("step_text", "expect")


def save_hints(session_dir: Path, episode: dict, hints) -> None:
    """Store the oracle's step_text / expect on the episode's step entries (episode.json)."""
    for step, hint in zip(episode["steps"], hints):
        step.update({key: getattr(hint, key) for key in HINT_KEYS if getattr(hint, key) is not None})
    (session_dir / "episode.json").write_text(json.dumps(episode, indent=2))


def with_hints(records: list[dict]) -> list[dict]:
    """Copy step_text / expect from each record's episode.json onto the record, where present."""
    episodes: dict[Path, dict[int, dict]] = {}
    out = []
    for record in records:
        session_dir = Path(record["screenshot"]).parent
        if session_dir not in episodes:
            steps = json.loads((session_dir / "episode.json").read_text())["steps"]
            episodes[session_dir] = {step["step"]: step for step in steps}
        step = episodes[session_dir][record["step"]]
        out.append({**record, **{key: step[key] for key in HINT_KEYS if key in step}})
    return out


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, default=20, help="seeds per app")
    parser.add_argument("--seed-start", type=int, default=100)
    parser.add_argument("--apps", nargs="*", default=None, help="app names (default: all in the split)")
    parser.add_argument("--split", choices=["train", "heldout"], default="train")
    parser.add_argument("--max-steps", type=int, default=10)
    parser.add_argument("--sessions-dir", type=Path, default=FACTORY_DATA_DIR / "sessions")
    parser.add_argument("--late-perturb", action="store_true", help="random actions just before the commit")
    parser.add_argument("--out", type=Path, default=None, help="default: data/factory/traces_<split>.jsonl")
    args = parser.parse_args()
    if args.seed_start + args.seeds > TRAIN_SEED_LIMIT:
        parser.error(f"training seeds must stay below {TRAIN_SEED_LIMIT}")
    out = args.out or FACTORY_DATA_DIR / f"traces_{args.split}.jsonl"

    from ddcu.env.factory import FACTORY_PREFIX, app_meta, is_heldout_app, list_apps
    from ddcu.env.factory_oracle import run_oracle
    from ddcu.env.miniwob_env import MiniWoBEnv
    from ddcu.teacher.export import collect, write_jsonl
    from ddcu.teacher.session import EPISODE_FILE, load_tokenizer
    from ddcu.train.traces import write_episode

    in_split = lambda name: is_heldout_app(name) == (args.split == "heldout")  # noqa: E731
    requested = [a.removeprefix(FACTORY_PREFIX) for a in args.apps] if args.apps else list_apps()
    apps = [a for a in requested if in_split(a) and (not args.late_perturb or app_meta(a).recoverable)]
    if skipped := sorted(set(requested) - set(apps)):
        print(f"skipping apps outside the {args.split} split: {', '.join(skipped)}")

    tokenizer = load_tokenizer()
    outcomes = Counter()
    start = time.perf_counter()
    with MiniWoBEnv() as env:
        for app in apps:
            task = f"{FACTORY_PREFIX}{app}"
            for seed in range(args.seed_start, args.seed_start + args.seeds):
                session_dir = args.sessions_dir / f"{app}_{seed}{'_late' * args.late_perturb}"
                if (session_dir / EPISODE_FILE).exists():
                    outcomes["skipped"] += 1
                    continue
                run = run_oracle(env, task, seed, tokenizer, args.max_steps)
                if args.late_perturb and run.result.success:
                    rng = random.Random(f"{app}:{seed}:late")
                    at = max(0, len(run.steps) - rng.randint(1, 2))
                    run = run_oracle(env, task, seed, tokenizer, args.max_steps, perturb=rng, perturb_at=at)
                    if run.ended_by_perturbation:
                        outcomes["ended by perturbation"] += 1
                        continue
                problems = run.errors + run.console_errors
                if problems or not run.result.success:
                    outcomes["failed"] += 1
                    print(f"{app} seed {seed}: FAILED (reward {run.result.reward}) "
                          f"{(problems or ['not solved'])[0][:200]}", flush=True)
                    continue
                steps, hints = run.recorded()
                episode = write_episode(session_dir, steps, run.result, tokenizer, args.max_steps)
                save_hints(session_dir, episode, hints)
                outcomes["success"] += 1
                print(f"{app} seed {seed}: success in {len(steps)} steps "
                      f"({time.perf_counter() - start:.0f} s total)", flush=True)

    names = {f"{FACTORY_PREFIX}{app}" for app in apps}
    in_scope = [r for r in collect(args.sessions_dir, source="factory") if r["task"] in names]
    records = [{**r, "group": "factory"} for r in with_hints(in_scope)]
    count = write_jsonl(records, out)
    print(f"episodes: {dict(outcomes)}")
    print(f"wrote {count} step records from {len({(r['task'], r['seed']) for r in records})} "
          f"successful episodes of {len({r['task'] for r in records})} apps to {out}")
    return 1 if outcomes["failed"] else 0


if __name__ == "__main__":
    sys.exit(main())
