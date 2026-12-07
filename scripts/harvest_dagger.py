"""DAgger harvest: our model plays the factory's train apps; each app's oracle labels every step.

    # on Modal (the model needs a GPU), one shard of apps per container:
    uv run modal run modal_app.py::script --name harvest_dagger.py --browser --gpu A10 \
        --args "--model-id checkpoints/merged/sft-f-venus --round 1 --shard 0 --shards 4"

At each step the oracle's action for the live page is the label, and the model's own action is
the one performed, so the model visits the states its mistakes lead to and learns to recover
from them. Only informative steps are kept:

- steps where the model disagrees with the oracle;
- every step after the model's first mistake (states the oracle traces never visit);
- the success screen, labeled DONE, unless the model already stops there unprompted. When it
  doesn't stop, up to POST_SUCCESS_STEPS of its extra actions are performed and every screen
  they lead to is labeled DONE as well (the page's reward is fixed once the task is solved), so
  the model also learns to stop after overshooting.

Apps whose oracle cannot recover (`recoverable: false`) stop right after the first mistake,
since later labels would be unreliable. A premature DONE from the model is recorded as a
mistake, and the oracle's action is performed instead so the episode goes on.

Kept steps are saved under data/dagger/<name>/sessions/<app>_<seed>/ and exported to
data/dagger/<name>/traces_<shard>.jsonl (name: r<round> unless given) in the factory record format, with
`source: "dagger"`. Seeds default to 300 + 100 * (round - 1) (oracle traces use 100..119; evaluation 1000+).
"""

from __future__ import annotations

import argparse
import json
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from ddcu.env.factory import FACTORY_PREFIX, app_meta, is_heldout_app, list_apps
from ddcu.env.factory_oracle import DONE_STEP_TEXT, OracleError, OracleStep, oracle_step
from ddcu.env.miniwob_env import MiniWoBEnv
from ddcu.eval.rollout import SharedModelPolicy
from ddcu.model.prompts import build_choices
from ddcu.types import Action, ActionType, Decision, EpisodeResult, Observation, Policy

TRAIN_SEED_LIMIT = 1000
POST_SUCCESS_STEPS = 2  # extra actions followed past a success the model did not stop at
HINT_KEYS = ("step_text", "expect")


def dagger_episode(env: MiniWoBEnv, policy: Policy, tokenizer, task: str, seed: int, max_steps: int,
                   recoverable: bool) -> tuple[list[tuple[Observation, OracleStep]], Counter]:
    """One episode; returns the kept (observation, oracle step) pairs and per-step counts."""
    stats: Counter = Counter()
    kept: list[tuple[Observation, OracleStep]] = []
    diverged = False
    obs = env.reset(task, seed, defer_end=True)
    policy.reset()
    for _ in range(max_steps):
        try:
            label = oracle_step(env, obs)
            offered = {c.action for c in build_choices(obs, tokenizer)}
        except (OracleError, ValueError):  # ValueError: more choices than labels
            stats["oracle_error"] += 1
            break
        if label.action not in offered:
            stats["oracle_not_offered"] += 1
            break
        action = policy.act(obs).action
        wrong = action != label.action
        stats["steps"] += 1
        stats["wrong"] += wrong
        if wrong or diverged:
            kept.append((obs, label))
        if wrong and not recoverable:
            break
        diverged |= wrong
        if action.type == ActionType.DONE:
            action = label.action  # a premature DONE: go on with the oracle's step
        obs, _, terminated, _, _ = env.step(action)
        if (pending := env.pending_reward()) is not None:
            if pending > 0:
                stats["solved"] += 1
                done = OracleStep(Action(ActionType.DONE), DONE_STEP_TEXT)
                for extra in range(POST_SUCCESS_STEPS + 1):
                    obs, _, _ = env.observe()  # the settled success screen
                    action = policy.act(obs).action
                    if action.type == ActionType.DONE:
                        if diverged and extra == 0:
                            kept.append((obs, done))
                        break
                    stats["missed_done"] += 1
                    kept.append((obs, done))
                    if extra < POST_SUCCESS_STEPS:
                        env.step(action)  # the reward is already set; see where overshooting leads
            else:
                stats["failed_end"] += 1
            env.finish_episode()
            break
        if terminated:
            break
    stats["episodes"] += 1
    stats["clean"] += not diverged
    return kept, stats


def save_episode(session_dir: Path, task: str, seed: int, kept, tokenizer, max_steps: int) -> list[dict]:
    """Write the kept steps as a session (screenshots + episode.json); return their records."""
    from ddcu.train.traces import write_episode

    steps = [(obs, Decision(action=step.action, confidence=1.0, path="decide")) for obs, step in kept]
    result = EpisodeResult(task_name=task, seed=seed, reward=1.0, success=True, decisions=[d for _, d in steps])
    episode = write_episode(session_dir, steps, result, tokenizer, max_steps)
    records = []
    for step, (_, hint) in zip(episode["steps"], kept):
        hints = {key: getattr(hint, key) for key in HINT_KEYS if getattr(hint, key) is not None}
        step.update(hints)
        records.append({
            "task": task, "group": "factory", "seed": seed, "step": step["step"],
            "screenshot": str(session_dir / step["screenshot"]), "observation": step["observation"],
            "choices": step["choices"], "label": step["label"], "action": step["action"],
            "reasoning": "", "success": True, "reward": 1.0, "source": "dagger", **hints,
        })
    (session_dir / "episode.json").write_text(json.dumps(episode, indent=2))
    return records


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-id", required=True, help="merged model dir (or HF id)")
    parser.add_argument("--round", type=int, default=1)
    parser.add_argument("--seeds", type=int, default=20, help="seeds per app")
    parser.add_argument("--seed-start", type=int, default=None, help="default 300 + 100 * (round - 1)")
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--shards", type=int, default=1, help="split the train apps into this many shards")
    parser.add_argument("--apps", nargs="*", default=None, help="app names (default: every train app in the shard)")
    parser.add_argument("--workers", type=int, default=6, help="browsers sharing the model")
    parser.add_argument("--max-steps", type=int, default=12)
    parser.add_argument("--name", default=None, help="output dir under data/dagger (default r<round>)")
    args = parser.parse_args()
    if args.seed_start is None:
        args.seed_start = 300 + 100 * (args.round - 1)
    if args.seed_start + args.seeds > TRAIN_SEED_LIMIT:
        parser.error(f"training seeds must stay below {TRAIN_SEED_LIMIT}")

    from ddcu.model.backbone import Backbone, BackboneConfig
    from ddcu.model.policies import AlwaysDecidePolicy
    from ddcu.teacher.session import load_tokenizer

    apps = args.apps or [a for a in list_apps() if not is_heldout_app(a)][args.shard::args.shards]
    if held := [a for a in apps if is_heldout_app(a)]:
        parser.error(f"held-out apps must not be harvested: {held}")
    root = Path("data/dagger") / (args.name or f"r{args.round}")
    out = root / f"traces_{args.shard}.jsonl"
    tokenizer = load_tokenizer()
    lock = threading.Lock()
    policy = SharedModelPolicy(AlwaysDecidePolicy(Backbone(BackboneConfig(model_id=args.model_id))), lock)
    totals: Counter = Counter()
    records: list[dict] = []
    start = time.perf_counter()

    def run_app(app: str) -> None:
        task, recoverable = f"{FACTORY_PREFIX}{app}", app_meta(app).recoverable
        app_stats, app_records = Counter(), []
        with MiniWoBEnv() as env:
            for seed in range(args.seed_start, args.seed_start + args.seeds):
                try:
                    kept, stats = dagger_episode(env, policy, tokenizer, task, seed, args.max_steps, recoverable)
                except Exception as e:  # one broken page must not stop the shard
                    app_stats["crashed"] += 1
                    print(f"{app} seed {seed}: {type(e).__name__}: {str(e)[:200]}", flush=True)
                    continue
                app_stats += stats
                if kept:
                    app_records += save_episode(root / "sessions" / f"{app}_{seed}", task, seed, kept,
                                                tokenizer, args.max_steps)
        with lock:
            totals.update(app_stats)
            records.extend(app_records)
            print(f"{app}: {app_stats['clean']}/{app_stats['episodes']} clean, {app_stats['wrong']}/"
                  f"{app_stats['steps']} steps wrong, {len(app_records)} kept "
                  f"({time.perf_counter() - start:.0f} s)", flush=True)

    with ThreadPoolExecutor(args.workers) as pool:
        list(pool.map(run_app, apps))
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w") as f:
        f.writelines(json.dumps(r) + "\n" for r in records)
    totals["kept"] = len(records)
    totals["seconds"] = round(time.perf_counter() - start)
    print(json.dumps(dict(totals)))
    (root / f"stats_{args.shard}.json").write_text(json.dumps(dict(totals), indent=2))


if __name__ == "__main__":
    main()
