"""S0 baselines: run a policy over the MiniWoB++ v1 suite and save results.

    uv run scripts/run_baseline.py --policy decide --seeds 3
    uv run scripts/run_baseline.py --policy cascade --threshold 0.9
    uv run scripts/run_baseline.py --policy decide --adapter checkpoints/sft/run/adapter   # S3 model
    uv run scripts/run_baseline.py --policy gate --adapter checkpoints/sft/run/adapter \
        --gate checkpoints/gate/run/gate.json --temperature 1.7                        # S4 gate
    uv run scripts/run_baseline.py --policy rl --rl-checkpoint checkpoints/rl/run/last  # S5 router
    uv run scripts/run_baseline.py --policy d1 --d1-model liquid/d1.3-ultra --split heldout --seeds 5
    uv run scripts/run_baseline.py --policy d1-cascade --model-id checkpoints/merged/sft-d --threshold 0.9
    uv run scripts/run_baseline.py --policy planner --model-id checkpoints/merged/sft-d --planner-check --planner-escalate
    uv run scripts/run_baseline.py --policy loop --loop-k 6 --loop-halt --model-id checkpoints/merged/echo-loop --split heldout
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from statistics import mean, median, quantiles

from ddcu.env.history import HISTORY_STYLES
from ddcu.env.miniwob_env import MiniWoBEnv
from ddcu.env.tasks import HELDOUT_TASKS, TASK_GROUPS, TRAIN_TASKS
from ddcu.eval.metrics import first_step_calibration
from ddcu.eval.rollout import run_suite, write_results_jsonl
from ddcu.eval.scripted import RandomPolicy


def build_backbone(args):
    """The model shared by every worker's policy (None for policies that bring their own)."""
    if args.policy in ("random", "rl", "d1"):
        return None
    from ddcu.model.backbone import Backbone, BackboneConfig

    return Backbone(BackboneConfig(
        model_id=args.model_id,
        adapter_path=str(args.adapter) if args.adapter else None,
        load_in_4bit=args.load_in_4bit,
        load_in_8bit=args.load_in_8bit,
        scorer_path=str(args.scorer) if args.scorer else None,
        keep_ratio=args.keep_ratio,
        decide_temperature=args.temperature,
    ))


def build_policy(args, backbone):
    if args.policy == "random":
        return RandomPolicy(seed=0)
    if args.policy == "rl":
        from ddcu.model.policies import RouterPolicy
        from ddcu.rl.train import load_rl_policy

        backbone, router = load_rl_policy(args.rl_checkpoint, decide_temperature=args.temperature)
        return RouterPolicy(backbone, router, max_new_tokens=args.max_new_tokens)
    if args.policy == "d1":
        from ddcu.model.d1 import D1Policy, D1Remote
        from ddcu.teacher.session import load_tokenizer

        return D1Policy(D1Remote(args.d1_model, args.budget_usd), load_tokenizer())
    from ddcu.model.policies import AlwaysDecidePolicy, AlwaysReasonPolicy, GatePolicy, ThresholdCascadePolicy

    if args.policy == "decide":
        return AlwaysDecidePolicy(backbone)
    if args.policy == "norepeat":
        from ddcu.model.policies import NoRepeatPolicy

        return NoRepeatPolicy(backbone)
    if args.policy == "loop":
        from ddcu.model.loop import LoopWorkspace
        from ddcu.model.policies import LoopPolicy

        path = args.loop or LoopWorkspace.default_path(args.model_id, args.adapter)
        return LoopPolicy(backbone, LoopWorkspace.load(path, backbone.model), args.loop_k, args.loop_halt)
    if args.policy == "reason":
        return AlwaysReasonPolicy(backbone, max_new_tokens=args.max_new_tokens)
    if args.policy == "remote":
        from ddcu.model.remote import RemoteEscalationPolicy
        from ddcu.teacher.api import OpenRouterTeacher

        from ddcu.model.remote import TeacherRemote

        return RemoteEscalationPolicy(backbone, TeacherRemote(OpenRouterTeacher(args.remote_model)), args.threshold)
    if args.policy == "d1-cascade":
        from ddcu.model.d1 import D1Remote
        from ddcu.model.remote import RemoteEscalationPolicy

        return RemoteEscalationPolicy(backbone, D1Remote(args.d1_model, args.budget_usd), args.threshold)
    if args.policy == "planner":
        from ddcu.model.d1 import D1Remote
        from ddcu.model.planner import LocalTeacher, Planner, PlannerPolicy
        from ddcu.teacher.api import OpenRouterTeacher

        d1 = D1Remote(args.d1_model, args.budget_usd) if args.planner_check or args.planner_escalate else None
        teacher = (LocalTeacher(backbone) if args.planner_local
                   else OpenRouterTeacher(args.remote_model, args.planner_effort))
        planner = Planner(teacher, args.budget_usd)
        return PlannerPolicy(backbone, planner, checker=d1 if args.planner_check else None,
                             remote=d1 if args.planner_escalate else None, threshold=args.threshold,
                             lazy=args.planner_lazy, max_calls=args.planner_max_calls)
    if args.policy == "completion":
        from ddcu.gate.completion import load_head
        from ddcu.model.policies import CompletionPolicy

        return CompletionPolicy(backbone, load_head(args.head, args.head_threshold))
    if args.policy == "gate":
        from ddcu.gate.model import Gate

        return GatePolicy(backbone, Gate.load(args.gate), max_new_tokens=args.max_new_tokens)
    return ThresholdCascadePolicy(backbone, args.threshold, max_new_tokens=args.max_new_tokens)


def step_latency_stats(results) -> dict:
    latencies = [d.latency_s for r in results for d in r.decisions]
    return {
        "mean": mean(latencies),
        "median": median(latencies),
        "p90": quantiles(latencies, n=10)[-1] if len(latencies) > 1 else latencies[0],
    }


def planner_stats(step_log: list[dict], episodes: int) -> dict:
    planned = [r for r in step_log if "replan" in r]
    reasons: dict[str, int] = {}
    for r in planned:
        key = r["replan"].split(":")[0]
        reasons[key] = reasons.get(key, 0) + 1
    return {
        "calls_per_episode": len(planned) / episodes,
        "steps_with_planner_call": len(planned) / len(step_log),
        "replan_reasons": reasons,
        "planner_s_mean_per_call": mean(r["planner_s"] for r in planned) if planned else 0.0,
        "check_s_mean": mean(r["check_s"] for r in step_log),
        "actor_s_mean": mean(r["latency_s"] - r["planner_s"] - r["check_s"] for r in step_log),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--policy", choices=["random", "decide", "norepeat", "reason", "cascade", "gate", "remote", "rl", "d1", "d1-cascade", "planner", "completion",
                                 "loop"],
                        required=True)
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument("--seed-offset", type=int, default=1000, help="keep eval seeds apart from training seeds")
    parser.add_argument("--max-steps", type=int, default=10)
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--threshold", type=float, default=0.9)
    parser.add_argument("--remote-model", default="qwen/qwen3.8-27b",
                        help="OpenRouter model for --policy remote (needs OPENROUTER_API_KEY)")
    parser.add_argument("--d1-model", default="liquid/d1.3-ultra",
                        help="OpenRouter Decisions model for --policy d1 / d1-cascade (needs OPENROUTER_API_KEY)")
    parser.add_argument("--budget-usd", type=float, default=5.0, help="stop a d1 run past this OpenRouter spend")
    parser.add_argument("--planner-effort", default="low", help="--policy planner: planner reasoning effort")
    parser.add_argument("--planner-check", action="store_true",
                        help="--policy planner: d1 yes/no check of each subgoal's expected outcome")
    parser.add_argument("--planner-local", action="store_true",
                        help="--policy planner: our own model (same weights as the actor) writes the plans")
    parser.add_argument("--planner-lazy", action="store_true",
                        help="--policy planner: first plan only when the local decide is unsure (no start plan)")
    parser.add_argument("--planner-max-calls", type=int, default=4, help="--policy planner: planner calls per episode")
    parser.add_argument("--planner-escalate", action="store_true",
                        help="--policy planner: escalate steps below --threshold to the d1 model")
    parser.add_argument("--loop-k", type=int, default=6, help="--policy loop: (maximum) loop iterations")
    parser.add_argument("--loop-halt", action="store_true",
                        help="--policy loop: stop once the argmax is unchanged for 2 iterations with margin > 0.5")
    parser.add_argument("--loop", type=Path, default=None,
                        help="--policy loop: loop.pt (default: in --adapter, else in --model-id)")
    parser.add_argument("--tasks", nargs="*", help="explicit task list (overrides --split)")
    parser.add_argument("--split", choices=["all", "train", "heldout"], default="all",
                        help="task set: all v2 tasks, training tasks, or held-out tasks")
    parser.add_argument("--model-id", default="Qwen/Qwen3-VL-2B-Instruct",
                        help="base model (HF id or a merged dir from scripts/merge_adapter.py)")
    parser.add_argument("--adapter", type=Path, default=None, help="LoRA adapter dir from scripts/train_sft.py")
    parser.add_argument("--scorer", type=Path, default=None, help="S1 TokenScorer checkpoint (screen tokenizer)")
    parser.add_argument("--keep-ratio", type=float, default=0.33, help="visual tokens kept with --scorer")
    parser.add_argument("--temperature", type=float, default=1.0,
                        help="decide readout temperature (temperature.json from scripts/gate_fit.py)")
    parser.add_argument("--gate", type=Path, default=None, help="gate.json from scripts/gate_fit.py (--policy gate)")
    parser.add_argument("--head", type=Path, default=None,
                        help="--policy completion: head.json from scripts/completion_fit.py")
    parser.add_argument("--head-threshold", type=float, default=None,
                        help="override the head's saved P(complete) threshold")
    parser.add_argument("--load-in-4bit", action="store_true",
                        help="NF4 base weights; use with --adapter for runs trained with --load-in-4bit")
    parser.add_argument("--load-in-8bit", action="store_true",
                        help="LLM.int8 base weights: near bf16 accuracy in about half the GPU memory")
    parser.add_argument("--previous-screen", action="store_true",
                        help="show the screen before the last action too (models trained with it)")
    parser.add_argument("--history", choices=HISTORY_STYLES, default="v2",
                        help="action history format; v1 for models trained before history v2 (SFT-f, sft-h)")
    parser.add_argument("--rl-checkpoint", type=Path, default=None,
                        help="checkpoint dir from scripts/train_rl.py, e.g. checkpoints/rl/run/last (--policy rl)")
    parser.add_argument("--must-stop", action="store_true",
                        help="factory tasks: solving does not end the episode; the policy must answer DONE")
    parser.add_argument("--workers", type=int, default=1,
                        help="browsers running tasks at once, sharing one model (Modal: 4; locally keep 1)")
    parser.add_argument("--out", type=Path, default=None,
                        help="default runs/baselines, runs/sft/<run> with --adapter, runs/rl/<run> with --rl-checkpoint")
    args = parser.parse_args()
    if args.policy == "completion" and args.head is None:
        parser.error("--policy completion needs --head")
    if args.policy == "gate" and args.gate is None:
        parser.error("--policy gate needs --gate")
    if args.policy == "rl" and args.rl_checkpoint is None:
        parser.error("--policy rl needs --rl-checkpoint")
    if args.policy == "rl" and args.workers > 1:
        parser.error("--policy rl loads a model per policy: use --workers 1")
    if args.out is None and args.policy == "rl":
        args.out = Path("runs/rl") / args.rl_checkpoint.parent.name
    if args.out is None and args.policy.startswith("d1"):
        args.out = Path("runs/d1")
    if args.out is None and args.policy == "planner":
        args.out = Path("runs/planner")
    if args.out is None and args.policy == "loop":
        args.out = Path("runs/loop") / (args.adapter.parent.name if args.adapter else Path(args.model_id).name)
    if args.out is None:
        args.out = Path("runs/sft") / args.adapter.parent.name if args.adapter else Path("runs/baselines")

    if not args.tasks:
        args.tasks = {"all": list(TASK_GROUPS), "train": list(TRAIN_TASKS), "heldout": list(HELDOUT_TASKS)}[args.split]
        name_suffix = "" if args.split == "all" else f"_{args.split}"
    else:
        name_suffix = ""
    name = f"{args.policy}{args.threshold}" if args.policy in ("cascade", "remote", "d1-cascade") else args.policy
    if args.policy.startswith("d1"):
        name += "_" + args.d1_model.split("/")[-1]
    if args.policy == "planner":
        name += f"_{args.planner_effort}" + "_lazy" * args.planner_lazy + "_check" * args.planner_check
        name += f"_esc{args.threshold}" * args.planner_escalate
        if args.planner_max_calls != 4:
            name += f"_max{args.planner_max_calls}"
    if args.policy == "loop":
        name = f"loop{args.loop_k}" + "_halt" * args.loop_halt
    if args.policy == "rl":
        name = f"rl_{args.rl_checkpoint.name}"  # e.g. rl_last, rl_update50
    if args.policy == "completion":
        name += f"_{args.head.stem}" + (f"_t{args.head_threshold:g}" if args.head_threshold is not None else "")
    name += name_suffix + "_stop" * args.must_stop + "_h1" * (args.history == "v1") + "_prev" * args.previous_screen
    if args.scorer:
        name += f"_keep{args.keep_ratio}"
    if args.temperature != 1.0:
        name += f"_t{args.temperature:g}"
    seeds = range(args.seed_offset, args.seed_offset + args.seeds)
    backbone = build_backbone(args)
    make_env = lambda: MiniWoBEnv(history=args.history, previous_screen=args.previous_screen)  # noqa: E731
    results, summary, policies = run_suite(make_env, lambda: build_policy(args, backbone), args.tasks, seeds,
                                           args.max_steps, workers=args.workers, must_stop=args.must_stop)
    summary["calibration"] = first_step_calibration(results)
    summary["step_latency_s"] = step_latency_stats(results)
    summary["escalated_fraction"] = mean(d.escalated for r in results for d in r.decisions)
    policy = policies[0]
    if hasattr(policy, "iterations_used"):
        used = [k for p in policies for k in p.iterations_used]
        summary["loop"] = {"mean_k": mean(used), "k_counts": dict(sorted(Counter(used).items()))}
    if hasattr(policy, "remote_cost_usd"):
        summary["remote_cost_usd"] = sum(p.remote_cost_usd for p in policies)

    if hasattr(policy, "step_log"):
        step_log = [r for p in policies for r in p.step_log]
        summary["planner"] = planner_stats(step_log, len(results))
        args.out.mkdir(parents=True, exist_ok=True)
        with (args.out / f"{name}.steps.jsonl").open("w") as f:
            f.writelines(json.dumps(r) + "\n" for r in step_log)
    write_results_jsonl(results, args.out / f"{name}.jsonl")
    (args.out / f"{name}.summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
