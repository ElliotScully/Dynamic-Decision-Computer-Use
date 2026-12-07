"""Where the benchmark data (apps, flows, bugs) lives."""

import os
from pathlib import Path


def bench_dir() -> Path:
    """`bench/` in the repo; `DDCU_BENCH_DIR` overrides it (scripts/run_testbench.py sets it
    next to the script, which is also right inside the Modal image)."""
    return Path(os.environ.get("DDCU_BENCH_DIR") or Path(__file__).resolve().parents[3] / "bench")
