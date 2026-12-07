"""Compare TestBench result files (scripts/run_testbench.py JSONL), clean runs only.

    uv run scripts/compare_testbench.py runs/testbench/a-clean.jsonl runs/testbench/b-clean.jsonl

Per file: pass rate with a 95% interval, and how the other runs failed:
- early_done: answered DONE before the check ever passed;
- broke: the check passed at some step, but no longer at the end;
- out_of_steps: never passed and never answered DONE;
- error: an invalid action or a crash.

Variants of one flow are correlated, so intervals come from a bootstrap over flows (each draw
takes a flow with all its variants and apps). Every file after the first is also compared with
the first on the runs both have: runs won and lost, and the paired bootstrap interval of the
difference. An interval that excludes 0 is a difference this benchmark can see.

With `--oracle <oracle run>` (run_testbench.py --policy oracle --bugs none), flows the check
cannot verify are left out: flows whose solver reloads the page (the model cannot reload, and the
checks pass without it), and flows whose check already passes partway through the solver's
steps (e.g. "add, complete, then uncheck": the check passes right after adding).
"""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

DRAWS = 2000
CATEGORIES = ("pass", "early_done", "broke", "out_of_steps", "error")


def load(path: Path) -> dict[str, dict]:
    runs = [json.loads(line) for line in path.open()]
    return {r["flow"]: r for r in runs if r["bug"] is None}


def category(r: dict) -> str:
    if r["success"]:
        return "pass"
    if r["error"]:
        return "error"
    if r["passed_at"] is not None:
        return "broke"
    return "early_done" if r["actions"] and r["actions"][-1] == "done" else "out_of_steps"


def flow_of(instance: str) -> str:
    """"todomvc-add~2@todomvc-es5" -> "todomvc-add"."""
    return instance.split("@")[0].split("~")[0]


def bootstrap(by_flow: dict[str, list[float]], rng: random.Random) -> tuple[float, float]:
    """95% interval of the mean over runs, resampling whole flows."""
    flows = list(by_flow)
    means = []
    for _ in range(DRAWS):
        values = [v for f in rng.choices(flows, k=len(flows)) for v in by_flow[f]]
        means.append(sum(values) / len(values))
    means.sort()
    return means[int(0.025 * DRAWS)], means[int(0.975 * DRAWS)]


def unverifiable(oracle_path: Path) -> set[str]:
    """Flow ids whose check passes without the whole task (see the module docstring)."""
    from ddcu.bench.flows import load_flows

    flows = {f.id: f for f in load_flows()}
    bad = {f.flow for f in flows.values() if f.needs_reload}
    for instance, r in load(oracle_path).items():
        if r["passed_at"] is not None and r["passed_at"] < len(flows[instance].oracle):
            bad.add(flow_of(instance))
    return bad


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("files", type=Path, nargs="+")
    parser.add_argument("--oracle", type=Path, help="oracle run: leave out flows the check cannot verify")
    args = parser.parse_args()
    rng = random.Random(0)
    results = [load(p) for p in args.files]
    if args.oracle:
        bad = unverifiable(args.oracle)
        print(f"leaving out {len(bad)} unverifiable flows: {', '.join(sorted(bad))}")
        results = [{i: r for i, r in runs.items() if flow_of(i) not in bad} for runs in results]
    width = max(len(p.stem) for p in args.files)
    print(f"{'file':<{width}}  runs  pass   95% interval     " + "  ".join(f"{c:>12}" for c in CATEGORIES[1:]))
    for path, runs in zip(args.files, results):
        by_flow = defaultdict(list)
        for instance, r in runs.items():
            by_flow[flow_of(instance)].append(float(r["success"]))
        counts = Counter(category(r) for r in runs.values())
        low, high = bootstrap(by_flow, rng)
        rate = counts["pass"] / len(runs)
        print(f"{path.stem:<{width}}  {len(runs):>4}  {rate:5.1%}  [{low:5.1%}, {high:5.1%}]  "
              + "  ".join(f"{counts[c]:>12}" for c in CATEGORIES[1:]))
    base = results[0]
    for path, runs in zip(args.files[1:], results[1:]):
        shared = sorted(set(base) & set(runs))
        diff = defaultdict(list)
        for instance in shared:
            diff[flow_of(instance)].append(float(runs[instance]["success"]) - float(base[instance]["success"]))
        won = sum(runs[i]["success"] and not base[i]["success"] for i in shared)
        lost = sum(base[i]["success"] and not runs[i]["success"] for i in shared)
        low, high = bootstrap(diff, rng)
        mean = sum(v for vs in diff.values() for v in vs) / len(shared)
        print(f"\n{path.stem} vs {args.files[0].stem}: {len(shared)} shared runs, won {won}, lost {lost}, "
              f"difference {mean:+.1%} [{low:+.1%}, {high:+.1%}]")


if __name__ == "__main__":
    main()
