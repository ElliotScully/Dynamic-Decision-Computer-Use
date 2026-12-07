"""Validate app-factory apps: the oracle must solve every seed with valid actions.

    uv run scripts/validate_apps.py account-settings --seeds 5
    uv run scripts/validate_apps.py --seeds 3            # every app in apps/factory/

Per app and seed: the oracle earns full reward within 10 steps; every oracle action
is an action the model is offered; every screen has at least 2 candidates; the
browser console shows no errors. Per app: utterances differ across seeds and the
same seed reproduces the same first screen. CPU only (headless Chrome, one browser
at a time). Exits 1 if any app fails. Rules: apps/factory/AUTHORING.md.
"""

from __future__ import annotations

import argparse
import os
import sys
import time

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")  # CPU only: the local GPU drives the display


def app_names(args: list[str]) -> list[str]:
    from ddcu.env.factory import FACTORY_PREFIX, list_apps

    names = [a.removeprefix(FACTORY_PREFIX).removesuffix(".html").rsplit("/", 1)[-1] for a in args]
    return names or list_apps()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("apps", nargs="*", help="app names (default: all)")
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--seed-start", type=int, default=0)
    args = parser.parse_args()

    from ddcu.env.factory_validate import validate_app
    from ddcu.env.miniwob_env import MiniWoBEnv
    from ddcu.teacher.session import load_tokenizer

    tokenizer = load_tokenizer()
    seeds = list(range(args.seed_start, args.seed_start + args.seeds))
    reports = []
    start = time.perf_counter()
    with MiniWoBEnv() as env:
        for name in app_names(args.apps):
            t0 = time.perf_counter()
            report = validate_app(env, name, seeds, tokenizer)
            reports.append(report)
            print(f"{'PASS' if report.passed else 'FAIL'}  {name}  ({time.perf_counter() - t0:.1f} s)", flush=True)

    width = max((len(r.name) for r in reports), default=3)
    print(f"\n{'app':<{width}}  result  size      seeds  utterances  mean steps")
    for r in reports:
        print(f"{r.name:<{width}}  {'PASS' if r.passed else 'FAIL':<6}  {r.size:<8}  {r.seeds:>5}  "
              f"{r.unique_utterances:>10}  {r.mean_steps:>10.1f}")
    for r in reports:
        for line in [f"FAIL {p}" for p in r.problems] + [f"warn {w}" for w in r.warnings]:
            print(f"{r.name}: {line}")
    failed = [r.name for r in reports if not r.passed]
    print(f"\n{len(reports) - len(failed)}/{len(reports)} apps passed in {time.perf_counter() - start:.0f} s")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
