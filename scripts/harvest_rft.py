"""Self-training harvest (rejection sampling): the model plays the factory's train apps and its
own successful episodes become training data.

    bash ops/local_job.sh uv run python scripts/harvest_rft.py --model-id checkpoints/merged/sft-f-venus \
        --load-in-4bit --name rft1

Every (app, seed) is attempted once greedily, then by sampling the decide readout at
`--temperature` until `--keep` attempts succeeded or `--attempts` attempts are spent, so the
sampling goes to the seeds the model gets wrong. The page's end is deferred (must-stop, as in the factory eval), so an
attempt counts only when the model solves the task *and* answers DONE itself on the success
screen. Every step of a counted attempt is kept, labeled with the model's own action, the DONE
included. Attempts with the same action sequence are kept once, and at most `--keep` per
(app, seed), shortest first.

So the stop decision is learned from the model's own successes: where it stopped and was
right. Early DONEs and never-stopped attempts are not kept, but are counted per app.

Output: data/rft/<name>/sessions/<app>_<seed>_<attempt>/ and data/rft/<name>/traces_train.jsonl
in the factory record format, plus stats.json. The DONE steps get `source: "rft-done"` and the
others `source: "rft"`, so training can weight the stop decisions on their own: each episode has
one DONE and several other steps. Seeds start at
500 + 100 * (round - 1), away from oracle (100..119), DAgger (300..499) and eval (1000+) seeds.
"""

from __future__ import annotations

import argparse
import json
import random
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from ddcu.env.factory import FACTORY_PREFIX, is_heldout_app, list_apps
from ddcu.env.miniwob_env import MiniWoBEnv
from ddcu.eval.rollout import SharedModelPolicy, run_episode
from ddcu.train.traces import RecordingPolicy, write_episode
from ddcu.types import ActionType, Decision, EpisodeResult, Observation

TRAIN_SEED_LIMIT = 1000


class SampledDecidePolicy:
    """The decide readout, sampled at `temperature` (0: argmax)."""

    def __init__(self, backbone, temperature: float, rng: random.Random):
        self.backbone = backbone
        self.temperature = temperature
        self.rng = rng

    def reset(self) -> None:
        pass

    def act(self, obs: Observation) -> Decision:
        from ddcu.model.decide import decide_readout, readout_decision

        start = time.perf_counter()
        readout = decide_readout(self.backbone, obs)
        decision = readout_decision(readout, time.perf_counter() - start)
        if self.temperature > 0:
            probs = (readout.logits / self.temperature).softmax(-1).tolist()
            i = self.rng.choices(range(len(probs)), weights=probs)[0]
            decision.action, decision.confidence = readout.choices[i].action, probs[i]
        return decision


def outcome(result: EpisodeResult, env: MiniWoBEnv) -> str:
    """success, early_done (DONE on an unsolved task), never_stopped (solved, no DONE) or failed."""
    if result.success:
        return "success"
    if result.decisions and result.decisions[-1].action.type == ActionType.DONE:
        return "early_done"
    pending = env.pending_reward()
    return "never_stopped" if pending is not None and pending > 0 else "failed"


def records_for(session_dir: Path, episode: dict, task: str, seed: int) -> list[dict]:
    return [{
        "task": task, "group": "factory", "seed": seed, "step": step["step"],
        "screenshot": str(session_dir / step["screenshot"]), "observation": step["observation"],
        "choices": step["choices"], "label": step["label"], "action": step["action"],
        "reasoning": "", "success": True, "reward": 1.0,
        "source": "rft-done" if step["action"]["type"] == "done" else "rft",
    } for step in episode["steps"]]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-id", required=True)
    parser.add_argument("--adapter", type=Path, default=None)
    parser.add_argument("--load-in-4bit", action="store_true")
    parser.add_argument("--round", type=int, default=1)
    parser.add_argument("--name", default=None, help="output dir under data/rft (default r<round>)")
    parser.add_argument("--seeds", type=int, default=4, help="seeds per app")
    parser.add_argument("--seed-start", type=int, default=None, help="default 500 + 100 * (round - 1)")
    parser.add_argument("--attempts", type=int, default=6, help="most attempts per (app, seed); the first is greedy")
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--keep", type=int, default=2, help="successful attempts kept per (app, seed)")
    parser.add_argument("--apps", nargs="*", default=None, help="default: every train app")
    parser.add_argument("--workers", type=int, default=4, help="browsers sharing the model")
    parser.add_argument("--max-steps", type=int, default=12)
    args = parser.parse_args()
    if args.seed_start is None:
        args.seed_start = 500 + 100 * (args.round - 1)
    if args.seed_start + args.seeds > TRAIN_SEED_LIMIT:
        parser.error(f"training seeds must stay below {TRAIN_SEED_LIMIT}")

    from ddcu.model.backbone import Backbone, BackboneConfig
    from ddcu.teacher.session import load_tokenizer

    apps = args.apps or [a for a in list_apps() if not is_heldout_app(a)]
    if held := [a for a in apps if is_heldout_app(a)]:
        parser.error(f"held-out apps must not be harvested: {held}")
    root = Path("data/rft") / (args.name or f"r{args.round}")
    tokenizer = load_tokenizer()
    backbone = Backbone(BackboneConfig(model_id=args.model_id, load_in_4bit=args.load_in_4bit,
                                       adapter_path=str(args.adapter) if args.adapter else None))
    lock = threading.Lock()
    totals: Counter = Counter()
    records: list[dict] = []
    start = time.perf_counter()

    def run_app(app: str) -> None:
        task = f"{FACTORY_PREFIX}{app}"
        stats, app_records = Counter(), []
        rng = random.Random(f"{args.name}/{app}")
        greedy = SharedModelPolicy(SampledDecidePolicy(backbone, 0.0, rng), lock)
        sampled = SharedModelPolicy(SampledDecidePolicy(backbone, args.temperature, rng), lock)
        with MiniWoBEnv() as env:
            for seed in range(args.seed_start, args.seed_start + args.seeds):
                wins: dict[tuple, tuple[int, list]] = {}  # action sequence -> (attempt, steps)
                successes = 0
                for attempt in range(args.attempts):
                    if successes >= args.keep:
                        break
                    recorder = RecordingPolicy(greedy if attempt == 0 else sampled)
                    try:
                        result = run_episode(env, recorder, task, seed, args.max_steps, must_stop=True)
                        kind = outcome(result, env)
                    except Exception as e:  # one broken page must not stop the harvest
                        stats["crashed"] += 1
                        print(f"{app} seed {seed}: {type(e).__name__}: {str(e)[:200]}", flush=True)
                        break
                    stats[kind] += 1
                    stats[f"greedy_{kind}"] += attempt == 0
                    if kind == "success":
                        successes += 1
                        key = tuple(str(d.action) for _, d in recorder.steps)
                        wins.setdefault(key, (attempt, recorder.steps))
                stats["seeds_solved"] += bool(wins)
                stats["seeds_rescued"] += bool(wins) and min(a for a, _ in wins.values()) > 0
                for attempt, steps in sorted(wins.values(), key=lambda w: len(w[1]))[:args.keep]:
                    result = EpisodeResult(task_name=task, seed=seed, reward=1.0, success=True,
                                           decisions=[d for _, d in steps])
                    session = root / "sessions" / f"{app}_{seed}_{attempt}"
                    app_records += records_for(session, write_episode(session, steps, result, tokenizer,
                                                                      args.max_steps), task, seed)
        with lock:
            totals.update(stats)
            records.extend(app_records)
            print(f"{app}: greedy {stats['greedy_success']}/{args.seeds}, rescued {stats['seeds_rescued']}, solved {stats['seeds_solved']}/"
                  f"{args.seeds} seeds, attempts {dict((k, stats[k]) for k in ('success', 'early_done', 'never_stopped', 'failed'))}, "
                  f"{len(app_records)} steps kept ({time.perf_counter() - start:.0f} s)", flush=True)

    with ThreadPoolExecutor(args.workers) as pool:
        list(pool.map(run_app, apps))
    root.mkdir(parents=True, exist_ok=True)
    with (root / "traces_train.jsonl").open("w") as f:
        f.writelines(json.dumps(r) + "\n" for r in records)
    totals.update(kept_steps=len(records), apps=len(apps), seconds=round(time.perf_counter() - start))
    print(json.dumps(dict(totals)))
    (root / "stats.json").write_text(json.dumps(dict(totals), indent=2))


if __name__ == "__main__":
    main()
