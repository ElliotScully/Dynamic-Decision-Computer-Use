"""Run the product benchmark (TestBench v0): written test flows on real web apps, with and
without injected bugs. See bench/apps/README.md, bench/flows/, bench/bugs/.

    uv run scripts/run_testbench.py --policy oracle                    # solvers prove the flows
    uv run scripts/run_testbench.py --policy scripted --bugs all
    uv run scripts/run_testbench.py --policy oracle --flows todomvc-es5 --bugs es5-toggle-dead
    # the model, on Modal only (the local GPU drives the display):
    uv run modal run modal_app.py::script --name run_testbench.py --browser --gpu A10 \
        --args "--policy model --model-id checkpoints/merged/sft-e-venus --bugs all --out bench/results/model.jsonl"

--flows / --bugs take comma-separated flow ids, instance ids, app names, bug ids or bug
families; --bugs also takes "all" (default) and "none". Every selected flow instance gets one
clean run, and variant 0 also one run per selected bug tied to its flow (variants may avoid the
bug's page or values). --variants N keeps each flow's first N variants (1: the original flows).
Output: a JSONL file with one record per run and a printed table (the telemetry-only detector
is the first reference row).
--workers browsers run at once: at most 2 on this machine, up to 8 on Modal, where the model
policy is shared between them.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

os.environ.setdefault("DDCU_BENCH_DIR", str(Path(__file__).resolve().parent.parent / "bench"))
if "--policy" in sys.argv and sys.argv[sys.argv.index("--policy") + 1] != "model":
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")  # CPU only: the local GPU drives the display

from ddcu.env.history import HISTORY_STYLES  # noqa: E402 (after the CUDA setting above)

MAX_WORKERS = 8 if os.environ.get("MODAL_IS_REMOTE") == "1" else 2


def build_model_policy(args):
    from ddcu.gate.completion import load_head
    from ddcu.model.backbone import Backbone, BackboneConfig
    from ddcu.model.policies import AlwaysDecidePolicy, CompletionPolicy

    backbone = Backbone(BackboneConfig(
        model_id=args.model_id,
        adapter_path=str(args.adapter) if args.adapter else None,
        load_in_4bit=args.load_in_4bit,
        load_in_8bit=args.load_in_8bit,
        scorer_path=str(args.scorer) if args.scorer else None,
        keep_ratio=args.keep_ratio,
    ))
    if args.head:
        return CompletionPolicy(backbone, load_head(args.head, args.head_threshold))
    if args.reason_tokens:
        from ddcu.model.policies import AlwaysReasonPolicy

        return AlwaysReasonPolicy(backbone, max_new_tokens=args.reason_tokens)
    if args.loop_k:
        from ddcu.model.loop import LoopWorkspace
        from ddcu.model.policies import LoopPolicy

        workspace = LoopWorkspace.load(LoopWorkspace.default_path(args.model_id, args.adapter), backbone.model)
        return LoopPolicy(backbone, workspace, args.loop_k, args.loop_halt)
    return AlwaysDecidePolicy(backbone)


def select_runs(flows, bugs, bug_filter: str):
    wanted = None if bug_filter == "all" else set(filter(None, bug_filter.split(",")))
    if bug_filter == "none":
        wanted = set()
    runs = []
    for flow in flows:
        runs.append((flow, None))
        if flow.variant:  # a bug targets the original flow's page or values, which variants change
            continue
        for bug in bugs:
            if bug.app == flow.app and flow.flow in bug.flows and (
                    wanted is None or {bug.id, bug.family, bug.app} & wanted):
                runs.append((flow, bug))
    return runs


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--policy", choices=["oracle", "scripted", "model"], required=True)
    parser.add_argument("--model-id", default="Qwen/Qwen3-VL-2B-Instruct", help="--policy model: HF id or path")
    parser.add_argument("--adapter", type=Path, help="--policy model: LoRA adapter directory")
    parser.add_argument("--scorer", type=Path, help="--policy model: screen-tokenizer checkpoint")
    parser.add_argument("--keep-ratio", type=float, default=0.33)
    parser.add_argument("--head", type=Path, default=None,
                        help="--policy model: stop by this task-complete head (scripts/completion_fit.py)")
    parser.add_argument("--head-threshold", type=float, default=None,
                        help="override the head's saved P(complete) threshold")
    parser.add_argument("--loop-k", type=int, default=0,
                        help="--policy model: decide through the looped workspace (loop.pt) for this many iterations")
    parser.add_argument("--reason-tokens", type=int, default=0,
                        help="--policy model: write up to this many tokens of reasoning before each answer")
    parser.add_argument("--no-repeat", action="store_true",
                        help="--policy model: never repeat an action that just changed nothing (NoRepeatPolicy)")
    parser.add_argument("--loop-halt", action="store_true",
                        help="--loop-k: stop once the argmax is unchanged for 2 iterations with margin > 0.5")
    parser.add_argument("--load-in-4bit", action="store_true",
                        help="NF4 base weights; use with --adapter for runs trained with --load-in-4bit")
    parser.add_argument("--load-in-8bit", action="store_true",
                        help="LLM.int8 base weights: near bf16 accuracy in about half the GPU memory")
    parser.add_argument("--previous-screen", action="store_true",
                        help="show the screen before the last action too (models trained with it)")
    parser.add_argument("--history", choices=HISTORY_STYLES, default="v2",
                        help="action history format; v1 for models trained before history v2 (SFT-f, sft-h)")
    parser.add_argument("--flows", default="", help="comma-separated flow ids / instance ids / apps (default: all)")
    parser.add_argument("--variants", type=int, default=None,
                        help="use only each flow's first N variants (1: the original flows; default all)")
    parser.add_argument("--bugs", default="all", help='"all", "none", or comma-separated bug ids / families / apps')
    parser.add_argument("--out", type=Path, default=None, help="results JSONL (default bench/results/<policy>.jsonl)")
    parser.add_argument("--workers", type=int, default=1, help=f"parallel browsers, at most {MAX_WORKERS}")
    parser.add_argument("--allow-local-model", action="store_true",
                        help="run --policy model outside Modal (uses the local GPU: don't, unless it is idle)")
    args = parser.parse_args()

    from ddcu.bench.bugs import load_bugs
    from ddcu.bench.flows import load_flows
    from ddcu.bench.heuristic import HeuristicPolicy
    from ddcu.bench.metrics import format_table, summarize
    from ddcu.bench.oracle import OraclePolicy
    from ddcu.bench.runner import run_flow
    from ddcu.env.web_env import WebEnv

    if args.policy == "model" and os.environ.get("MODAL_IS_REMOTE") != "1" and not args.allow_local_model:
        parser.error("--policy model runs on Modal only (see the command in this script's docstring)")
    workers = min(max(args.workers, 1), MAX_WORKERS)
    if args.policy == "model":
        from ddcu.eval.rollout import SharedModelPolicy

        lock = threading.Lock()
        if args.no_repeat:  # stateful per run: a fresh policy per flow over the shared backbone
            from ddcu.model.policies import NoRepeatPolicy

            backbone = build_model_policy(args).backbone
            make_policy = lambda env, flow: SharedModelPolicy(NoRepeatPolicy(backbone), lock)  # noqa: E731
        else:
            model = SharedModelPolicy(build_model_policy(args), lock)  # stateless decide policy
            make_policy = lambda env, flow: model  # noqa: E731
    elif args.policy == "oracle":
        make_policy = lambda env, flow: OraclePolicy(env, flow.oracle)  # noqa: E731
    else:
        make_policy = lambda env, flow: HeuristicPolicy()  # noqa: E731

    flows = load_flows(only=[f for f in args.flows.split(",") if f])
    if args.variants is not None:
        flows = [f for f in flows if f.variant < args.variants]
    runs = select_runs(flows, load_bugs(), args.bugs)
    out = args.out or Path("bench/results") / f"{args.policy}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    print(f"{len(flows)} flows, {len(runs)} runs ({sum(b is None for _, b in runs)} clean), {workers} browser(s)")

    local = threading.local()
    envs: list[WebEnv] = []
    lock = threading.Lock()

    def execute(run):
        if not hasattr(local, "env"):
            local.env = WebEnv(history=args.history, previous_screen=args.previous_screen)
            envs.append(local.env)
        flow, bug = run
        record = run_flow(local.env, flow, bug, make_policy)
        with lock:
            records.append(record)
            sink.write(json.dumps(record) + "\n")
            sink.flush()
            mark = "ok  " if record["success"] else "FAIL"
            print(f"[{len(records)}/{len(runs)}] {mark} {record['flow']:<48} {record['bug'] or 'clean':<28} "
                  f"steps={record['steps']} report={record['report']['bug']}", flush=True)

    records: list[dict] = []
    start = time.perf_counter()
    with out.open("w") as sink:
        try:
            with ThreadPoolExecutor(workers) as pool:
                list(pool.map(execute, runs))
        finally:
            for env in envs:
                env.close()
    rows = {"telemetry-only baseline": summarize(records, "detector"), f"policy: {args.policy}": summarize(records)}
    print(f"\n{len(records)} runs in {time.perf_counter() - start:.0f} s -> {out}\n")
    print(format_table(rows))
    out.with_suffix(".summary.json").write_text(json.dumps(rows, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
