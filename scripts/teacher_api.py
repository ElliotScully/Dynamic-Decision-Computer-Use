"""Play MiniWoB episodes with an API teacher and summarize success and cost.

Bake-off between teachers (separate session roots per teacher):
    uv run scripts/teacher_api.py --teacher sol --root data/teacher/bakeoff/sol
    uv run scripts/teacher_api.py --teacher neon --root data/teacher/bakeoff/neon

Generation with the chosen teacher (into the normal sessions dir):
    uv run scripts/teacher_api.py --teacher sol --eval-seeds 15 --multistep-seeds 40 --seed-start 0

Sessions resume, so rerunning after an interruption continues where it stopped.
Open-weight models through OpenRouter:
    uv run scripts/teacher_api.py --teacher openrouter --model qwen/qwen3.8-27b --root ...

Needs OPENAI_API_KEY, GEMINI_API_KEY or OPENROUTER_API_KEY.
"""

from __future__ import annotations

import argparse
import json
import threading
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from statistics import mean

from ddcu.env.miniwob_env import MiniWoBEnv
from ddcu.env.tasks import NON_REPLAYABLE_TASKS, TASK_GROUPS, TRAIN_TASKS
from ddcu.teacher.api import TEACHERS
from ddcu.teacher.driver import play_episode
from ddcu.teacher.session import SESSIONS_DIR, load_tokenizer


def episodes(args) -> list[tuple[str, int]]:
    out = []
    for task in TRAIN_TASKS:
        if task in NON_REPLAYABLE_TASKS or (args.tasks and task not in args.tasks):
            continue
        n = args.eval_seeds if TASK_GROUPS[task] == "evaluation" else args.multistep_seeds
        out += [(task, seed) for seed in range(args.seed_start, args.seed_start + n)]
    return out


def summarize(results: list[dict]) -> dict:
    by_group = defaultdict(list)
    for r in results:
        by_group[r["group"]].append(r["success"])
    return {
        "episodes": len(results),
        "success_rate": mean(r["success"] for r in results),
        "success_rate_by_group": {g: mean(s) for g, s in sorted(by_group.items())},
        "errors": sum(r["error"] is not None for r in results),
        "total_cost_usd": sum(r["cost_usd"] for r in results),
        "cost_per_step_usd": sum(r["cost_usd"] for r in results) / max(1, sum(r["calls"] for r in results)),
        "mean_output_tokens_per_call": sum(r["output_tokens"] for r in results) / max(1, sum(r["calls"] for r in results)),
        "mean_latency_per_call_s": sum(r["latency_s"] for r in results) / max(1, sum(r["calls"] for r in results)),
        "per_task_success": {
            t: f"{sum(r['success'] for r in results if r['task'] == t)}/{sum(r['task'] == t for r in results)}"
            for t in dict.fromkeys(r["task"] for r in results)
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--teacher", choices=list(TEACHERS), required=True)
    parser.add_argument("--model", help="provider model id (default: the teacher's default)")
    parser.add_argument("--effort", default="high", help="reasoning effort / thinking level")
    parser.add_argument("--root", type=Path, default=SESSIONS_DIR)
    parser.add_argument("--seed-start", type=int, default=200, help="training seeds only (< 1000)")
    parser.add_argument("--eval-seeds", type=int, default=2)
    parser.add_argument("--multistep-seeds", type=int, default=3)
    parser.add_argument("--tasks", nargs="*")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    assert args.seed_start + max(args.eval_seeds, args.multistep_seeds) <= 1000, "seeds >= 1000 are eval seeds"

    model = {"model": args.model} if args.model else {}
    teacher = TEACHERS[args.teacher](**model, effort=args.effort)
    tokenizer = load_tokenizer()
    local = threading.local()
    envs = []

    def run(task: str, seed: int) -> dict:
        if not hasattr(local, "env"):
            local.env = MiniWoBEnv()
            envs.append(local.env)
        try:
            return play_episode(local.env, tokenizer, teacher, task, seed, args.root / f"{task}_{seed}")
        except Exception as exc:  # keep the batch going; report at the end
            return {"task": task, "seed": seed, "group": TASK_GROUPS[task], "success": False,
                    "steps": 0, "calls": 0, "cost_usd": 0.0, "output_tokens": 0, "latency_s": 0.0,
                    "error": f"{type(exc).__name__}: {exc}"}

    work = episodes(args)
    print(f"{teacher.name}: {len(work)} episodes -> {args.root}", flush=True)
    results = []
    try:
        with ThreadPoolExecutor(args.workers) as pool:
            futures = [pool.submit(run, task, seed) for task, seed in work]
            for future in as_completed(futures):
                r = future.result()
                results.append(r)
                print(f"[{len(results)}/{len(work)}] {r['task']} {r['seed']}: success={r['success']} "
                      f"steps={r['steps']} ${r['cost_usd']:.3f}" + (f" ERROR {r['error']}" if r["error"] else ""),
                      flush=True)
    finally:
        for env in envs:
            env.close()

    summary = {"teacher": teacher.name, **summarize(results)}
    args.root.mkdir(parents=True, exist_ok=True)
    (args.root / "summary.json").write_text(json.dumps(summary, indent=2))
    (args.root / "episodes.jsonl").write_text("".join(json.dumps(r) + "\n" for r in results))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
