"""Paired comparison of two models on the held-out factory apps (must stop), v1 and v2 pooled.

    uv run python scripts/compare_factory.py local-fidelity local-fv2 [--file decide_stop.jsonl]

Reads runs/factory/<name>/<file> and runs/factory-v2/<name>/<file> when present (by default
the one must-stop result, *_stop.jsonl, whatever the policy), keeps the
(task, seed) episodes both models ran, and resamples apps (with their seeds) for a 95% interval
on the difference in success rate. Apps, not episodes, are the unit: seeds of one app move together.
"""

from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path

SETS = (Path("runs/factory"), Path("runs/factory-v2"))


def load(name: str, file: str | None) -> dict[tuple[str, int], bool]:
    episodes = {}
    for root in SETS:
        paths = [root / name / file] if file else sorted((root / name).glob("*_stop.jsonl"))
        if len(paths) > 1:
            raise SystemExit(f"several results in {root / name}: pass --file")
        for path in paths:
            for line in path.open() if path.exists() else []:
                r = json.loads(line)
                episodes[(r["task_name"], r["seed"])] = bool(r["success"])
    return episodes


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("base")
    parser.add_argument("other")
    parser.add_argument("--file", help="result file name (default: the run's *_stop.jsonl)")
    parser.add_argument("--samples", type=int, default=10000)
    args = parser.parse_args()

    a, b = load(args.base, args.file), load(args.other, args.file)
    shared = sorted(a.keys() & b.keys())
    if not shared:
        raise SystemExit("no episodes in common")
    by_app: dict[str, list[float]] = defaultdict(list)
    for key in shared:
        by_app[key[0]].append(float(b[key]) - float(a[key]))
    apps = list(by_app.values())
    n = len(shared)
    diff = sum(map(sum, apps)) / n
    rng = random.Random(0)
    stats = []
    for _ in range(args.samples):
        draw = [rng.choice(apps) for _ in apps]
        stats.append(sum(map(sum, draw)) / sum(map(len, draw)))
    stats.sort()
    lo, hi = stats[int(0.025 * args.samples)], stats[int(0.975 * args.samples)]
    print(f"{len(apps)} apps, {n} episodes")
    print(f"{args.base}: {sum(a[k] for k in shared)}/{n}   {args.other}: {sum(b[k] for k in shared)}/{n}")
    print(f"difference {100 * diff:+.1f} points, 95% CI [{100 * lo:+.1f}, {100 * hi:+.1f}]")


if __name__ == "__main__":
    main()
