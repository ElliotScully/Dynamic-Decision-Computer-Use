"""Hindsight subgoals for training traces, so the decide actor learns to follow "Current step:".

For each episode, the teacher (Qwen3.8-27B through OpenRouter, text only) sees the task and the
gold actions, and writes one planner-style subgoal per step ({"do", "expect"}, in the planner's
format, see ddcu.model.planner). Each step is written out again with "Current step: <do>" appended
to its task text, the way PlannerPolicy prompts the actor at inference, under source "<source>-subgoal".
The original traces are not modified; train on both files so prompts without a subgoal still work.

    OPENROUTER_API_KEY=... uv run python scripts/label_subgoals.py \
        data/teacher/traces_v2_train.jsonl data/teacher/traces_v1_valid_train.jsonl \
        data/self/traces_v1_valid_train.jsonl --out data/subgoals/train.jsonl --budget-usd 3
"""

from __future__ import annotations

import argparse
import copy
import json
import threading
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from ddcu.model.planner import parse_plan
from ddcu.teacher.api import OpenRouterTeacher

PROMPT = """A small GUI agent completed the task below with the listed actions. For each action,
write the instruction a planner would have given for that step, so the agent learns to follow
planner instructions. Name elements by their visible text or role, never by [index].
Reply with only a JSON list with exactly one item per action, in order:
[{{"do": "<the instruction for that action>", "expect": "<what the screen shows after it>"}}]

Task: {task}

Actions:
{actions}"""


def element(candidates: list[dict], index: int | None) -> str:
    if index is None or not 0 <= index < len(candidates):
        return "the page"
    c = candidates[index]
    text = (c.get("text") or "").strip()[:60]
    return f'{c["role"]} "{text}"' if text else c["role"]


def describe(record: dict) -> str:
    action, cands = record["action"], record["observation"]["candidates"]
    kind, target = action["type"], element(cands, action.get("candidate"))
    if kind == "type":
        return f'type "{action["text"]}" into {target}'
    if kind == "press_key":
        return f"press {action['text']}"
    if kind == "scroll":
        return f"scroll {action['text']} in {target}"
    if kind == "drag":
        dest = action.get("target")
        to = element(cands, dest) if isinstance(dest, int) else action.get("text") or action.get("point")
        return f"drag {target} to {to}"
    if kind == "done":
        return "stop: the task is complete"
    return f"click {target}"


def episodes(paths: list[Path]) -> list[list[dict]]:
    groups = defaultdict(list)
    for path in paths:
        for line in path.open():
            record = json.loads(line)
            groups[(str(path), record["task"], record["seed"])].append(record)
    return [sorted(steps, key=lambda r: r["step"]) for steps in groups.values()]


def with_subgoal(record: dict, subgoal) -> dict:
    out = copy.deepcopy(record)
    out["observation"]["task"] += f"\nCurrent step: {subgoal.do}"
    out["subgoal"] = {"do": subgoal.do, "expect": subgoal.expect}
    out["source"] = f"{record.get('source', 'teacher')}-subgoal"
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("traces", nargs="+", type=Path)
    parser.add_argument("--out", type=Path, default=Path("data/subgoals/train.jsonl"))
    parser.add_argument("--model", default="qwen/qwen3.8-27b")
    parser.add_argument("--effort", default="low")
    parser.add_argument("--budget-usd", type=float, default=3.0)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--limit", type=int, default=0, help="first N episodes only (0 = all)")
    args = parser.parse_args()

    teacher = OpenRouterTeacher(args.model, args.effort)
    todo = episodes(args.traces)[: args.limit or None]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if args.out.exists():  # resume
        done = {(r["task"], r["seed"], r["step"], r["screenshot"]) for r in map(json.loads, args.out.open())}
    todo = [ep for ep in todo if (ep[0]["task"], ep[0]["seed"], ep[0]["step"], ep[0]["screenshot"]) not in done]
    lock, spent, stats = threading.Lock(), [0.0], defaultdict(int)

    def label(steps: list[dict]) -> list[dict]:
        if spent[0] > args.budget_usd:
            return []
        actions = "\n".join(f"{i}. {describe(r)}" for i, r in enumerate(steps, 1))
        reply = teacher.ask(PROMPT.format(task=steps[0]["observation"]["task"], actions=actions), None)
        with lock:
            spent[0] += reply.cost_usd(args.model)
        plan = parse_plan(reply.text)
        if len(plan) != len(steps):
            stats["mismatched"] += 1
            return []
        return [with_subgoal(r, s) for r, s in zip(steps, plan)]

    with args.out.open("a") as f, ThreadPoolExecutor(args.workers) as pool:
        for n, future in enumerate(as_completed(pool.submit(label, ep) for ep in todo), 1):
            try:
                records = future.result()
            except RuntimeError as exc:
                stats["failed"] += 1
                print("failed:", exc)
                continue
            with lock:
                for r in records:
                    f.write(json.dumps(r) + "\n")
                stats["steps"] += len(records)
                stats["episodes"] += bool(records)
            if n % 50 == 0:
                f.flush()
                print(f"{n}/{len(todo)} episodes, ${spent[0]:.3f}, {dict(stats)}", flush=True)
    print(f"done: ${spent[0]:.3f}, {dict(stats)} -> {args.out}")


if __name__ == "__main__":
    main()
