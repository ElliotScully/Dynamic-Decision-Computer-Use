"""Benchmark metrics from run records (dicts, one per (flow, clean or bugged app) run).

Clean runs: flow completion rate and false-alarm rate (a bug reported on a clean app).
Bugged runs: run-level recall (bug reported), precision (reports on bugged runs over all
reports, clean-app false alarms included), masked rate (the flow passed although a bug was
present) and masked-unreported rate (passed and nothing reported). `bug_recall` counts a bug as
found if any of its flow runs reported it. Reports come from `report_key` ("report" for the
agent, "detector" for the telemetry-only baseline).
"""

from __future__ import annotations

from collections import defaultdict
from statistics import mean, median


def _rate(flags: list[bool]) -> float | None:
    return sum(flags) / len(flags) if flags else None


def _p90(values: list[float]) -> float | None:
    return sorted(values)[min(len(values) - 1, int(0.9 * len(values)))] if values else None


def summarize(records: list[dict], report_key: str = "report") -> dict:
    clean = [r for r in records if r["bug"] is None]
    bugged = [r for r in records if r["bug"] is not None]
    reported = lambda r: r[report_key]["bug"]  # noqa: E731
    true_pos = sum(reported(r) for r in bugged)
    false_pos = sum(reported(r) for r in clean)
    by_family = defaultdict(list)
    by_bug = defaultdict(list)
    for r in bugged:
        by_family[r["family"]].append(reported(r))
        by_bug[r["bug"]].append(reported(r))
    step_latencies = [r["latency_s"] / max(r["steps"], 1) for r in records if r["steps"]]
    return {
        "clean_runs": len(clean),
        "flow_completion": _rate([r["success"] for r in clean]),
        "false_alarm_rate": _rate([reported(r) for r in clean]),
        "bugged_runs": len(bugged),
        "recall": _rate([reported(r) for r in bugged]),
        "precision": true_pos / (true_pos + false_pos) if true_pos + false_pos else None,
        "masked_rate": _rate([r["success"] for r in bugged]),
        "masked_unreported_rate": _rate([r["success"] and not reported(r) for r in bugged]),
        "bug_recall": _rate([any(flags) for flags in by_bug.values()]),
        "recall_by_family": {f: _rate(flags) for f, flags in sorted(by_family.items())},
        "bugged_flow_completion": _rate([r["success"] for r in bugged]),
        "mean_steps": mean(r["steps"] for r in records) if records else None,
        "median_step_s": median(step_latencies) if step_latencies else None,
        "p90_step_s": _p90(step_latencies),
    }


def format_table(rows: dict[str, dict]) -> str:
    """One line per detector/agent, columns as in `summarize`."""
    fmt = lambda v: "  n/a" if v is None else f"{100 * v:5.1f}"  # noqa: E731
    lines = [f"{'row':<28} {'flow%':>6} {'FA%':>6} {'recall%':>8} {'prec%':>6} {'masked%':>8} {'maskedU%':>9} {'bug_rec%':>9}"]
    for name, s in rows.items():
        lines.append(f"{name:<28} {fmt(s['flow_completion'])} {fmt(s['false_alarm_rate'])} {fmt(s['recall']):>8} "
                     f"{fmt(s['precision'])} {fmt(s['masked_rate']):>8} {fmt(s['masked_unreported_rate']):>9} "
                     f"{fmt(s['bug_recall']):>9}")
    return "\n".join(lines)
