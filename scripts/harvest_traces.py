"""Harvest self-generated SFT traces: always-reason rollouts of our model on training seeds.

    uv run scripts/harvest_traces.py --seeds 20                  # seeds 100..119 of every training task
    uv run scripts/harvest_traces.py --tasks login-user --seeds 5 --seed-start 200

Every episode is saved under data/self/sessions/<task>_<seed>/ (existing ones are
skipped, so reruns resume). At the end the successful episodes are exported to
data/self/traces.jsonl in the teacher record format, with `source: "self"`.
Seeds must stay below 1000 (evaluation uses 1000+); the teacher queue uses 0..39,
so the default start of 100 gives screens the teacher has not seen.
"""

from __future__ import annotations

import argparse
import time
from collections import Counter
from pathlib import Path

from ddcu.env.tasks import TRAIN_TASKS
from ddcu.teacher.export import write_jsonl
from ddcu.teacher.session import EPISODE_FILE
from ddcu.train.traces import SELF_SESSIONS_DIR, SELF_TRACES_PATH, harvest_episode, self_records

TRAIN_SEED_LIMIT = 1000


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, default=20, help="seeds per task")
    parser.add_argument("--seed-start", type=int, default=100)
    parser.add_argument("--tasks", nargs="*", default=TRAIN_TASKS)
    parser.add_argument("--max-steps", type=int, default=10)
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--adapter", type=Path, default=None, help="LoRA adapter dir (harvest with an SFT model)")
    parser.add_argument("--sessions-dir", type=Path, default=SELF_SESSIONS_DIR)
    parser.add_argument("--out", type=Path, default=SELF_TRACES_PATH)
    args = parser.parse_args()
    if args.seed_start + args.seeds > TRAIN_SEED_LIMIT:
        parser.error(f"training seeds must stay below {TRAIN_SEED_LIMIT}")

    from ddcu.env.miniwob_env import MiniWoBEnv
    from ddcu.model.backbone import Backbone, BackboneConfig
    from ddcu.model.policies import AlwaysReasonPolicy

    backbone = Backbone(BackboneConfig(adapter_path=str(args.adapter) if args.adapter else None))
    policy = AlwaysReasonPolicy(backbone, max_new_tokens=args.max_new_tokens)
    outcomes = Counter()
    start = time.perf_counter()
    with MiniWoBEnv() as env:
        for task in args.tasks:
            for seed in range(args.seed_start, args.seed_start + args.seeds):
                session_dir = args.sessions_dir / f"{task}_{seed}"
                if (session_dir / EPISODE_FILE).exists():
                    outcomes["skipped"] += 1
                    continue
                episode = harvest_episode(env, policy, backbone.tokenizer, task, seed, session_dir, args.max_steps)
                outcomes["success" if episode["success"] else "failed"] += 1
                print(f"{task} seed {seed}: {'success' if episode['success'] else 'failed'} "
                      f"in {len(episode['steps'])} steps ({time.perf_counter() - start:.0f} s total)", flush=True)

    records = self_records(args.sessions_dir)
    count = write_jsonl(records, args.out)
    print(f"episodes: {dict(outcomes)}")
    print(f"wrote {count} step records from {len({(r['task'], r['seed']) for r in records})} "
          f"successful episodes to {args.out}")
    print(f"steps by group: {dict(Counter(r['group'] for r in records))}")


if __name__ == "__main__":
    main()
