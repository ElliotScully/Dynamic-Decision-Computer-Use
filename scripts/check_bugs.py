"""Check that every bug's source patches apply exactly once and that its flows exist.

    uv run scripts/check_bugs.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))


def main() -> int:
    from ddcu.bench.bugs import load_bugs
    from ddcu.bench.flows import load_flows
    from ddcu.bench.paths import bench_dir

    flows = load_flows()
    flows_by_app = {(f.flow, f.app) for f in flows}
    problems = []
    for bug in load_bugs():
        for patch in bug.source:
            text = (bench_dir() / "apps" / bug.app / "site" / patch["file"]).read_text()
            count = text.count(patch["find"])
            if count != 1:
                problems.append(f"{bug.id}: {patch['file']} has {count} matches for {patch['find'][:50]!r}")
        for flow in bug.flows:
            if (flow, bug.app) not in flows_by_app:
                problems.append(f"{bug.id}: no flow {flow!r} for app {bug.app}")
        if not (bug.source or bug.js or bug.css or bug.faults):
            problems.append(f"{bug.id}: empty patch")
    print("\n".join(problems) or "all bug patches apply")
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
