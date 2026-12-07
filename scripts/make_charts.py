"""Draw the README charts into docs/img/ from the run files (TestBench and factory) and from
numbers recorded in docs/results.md (the earlier benchmarks, whose run files are not kept).

    uv run --with matplotlib python scripts/make_charts.py

Intervals are 95% bootstrap intervals: TestBench resamples flows (variants of a flow move
together, scripts/compare_testbench.py); the factory resamples apps with their seeds
(scripts/compare_factory.py). TestBench leaves out the flows its checks cannot verify, found
by the oracle audit run.
"""

from __future__ import annotations

import importlib.util
import json
import random
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

OUT = Path("docs/img")
TESTBENCH = Path("runs/testbench")
ORACLE = TESTBENCH / "oracle-audit-clean.jsonl"

INK, INK_2, GRID, SURFACE = "#191919", "#666666", "#e6e6e6", "#ffffff"
BLUE, BLUE_LIGHT, ORANGE, AQUA = "#257de0", "#9dc8f7", "#f47230", "#00b894"


def _module(name: str):
    spec = importlib.util.spec_from_file_location(name, Path("scripts") / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


compare_testbench = _module("compare_testbench")
UNVERIFIABLE = compare_testbench.unverifiable(ORACLE)


def testbench(name: str) -> tuple[float, float, float, int]:
    """Success rate on the verifiable clean runs, with its 95% interval and run count."""
    runs = compare_testbench.load(TESTBENCH / f"{name}-clean.jsonl")
    by_flow = defaultdict(list)
    for instance, r in runs.items():
        if compare_testbench.flow_of(instance) not in UNVERIFIABLE:
            by_flow[compare_testbench.flow_of(instance)].append(float(r["success"]))
    values = [v for vs in by_flow.values() for v in vs]
    low, high = compare_testbench.bootstrap(by_flow, random.Random(0))
    return sum(values) / len(values), low, high, len(values)


def factory(name: str) -> tuple[float, float, float, int]:
    """Must-stop success on the held-out factory apps, v1 and v2 pooled, with its 95% interval."""
    by_app = defaultdict(list)
    for root in (Path("runs/factory"), Path("runs/factory-v2")):
        for path in sorted((root / name).glob("*_stop.jsonl")):
            for line in path.open():
                r = json.loads(line)
                by_app[r["task_name"]].append(float(r["success"]))
    apps = list(by_app.values())
    rng = random.Random(0)
    stats = sorted(
        sum(map(sum, draw)) / sum(map(len, draw))
        for draw in ([rng.choice(apps) for _ in apps] for _ in range(10000))
    )
    n = sum(map(len, apps))
    return sum(map(sum, apps)) / n, stats[250], stats[9750], n


def style(ax, xlabel: str = "", ylabel: str = "") -> None:
    ax.set_facecolor(SURFACE)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=INK_2, labelsize=10, length=0)
    ax.set_xlabel(xlabel, color=INK_2, fontsize=10)
    ax.set_ylabel(ylabel, color=INK_2, fontsize=10)


def title(fig, text: str, sub: str) -> None:
    fig.text(0.015, 0.97, text, fontsize=14, fontweight="bold", color=INK, va="top")
    fig.text(0.015, 0.905, sub, fontsize=10, color=INK_2, va="top")


def save(fig, name: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / name, dpi=160, facecolor=SURFACE)
    plt.close(fig)
    print(OUT / name)


def bars(ax, labels, values, colors, fmt="{:.0f}%") -> None:
    """Horizontal bars with value labels; a None value is marked "not run"."""
    y = range(len(labels))
    ax.barh(y, [v or 0 for v in values], height=0.6, color=colors, edgecolor=SURFACE, linewidth=2)
    ax.set_yticks(list(y), labels, color=INK, fontsize=10)
    ax.invert_yaxis()
    top = max(v for v in values if v is not None)
    for i, v in enumerate(values):
        text = "not run" if v is None else fmt.format(v)
        ax.text((v or 0) + top * 0.01, i, text, va="center", fontsize=10, color=INK if v else INK_2)


def progress() -> None:
    """SFT-e -> SFT-f: teaching the model to stop (docs/results.md, 2026-12-03/04)."""
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4), sharey=True)
    rows = ["Scripted keyword clicker", "Before app-factory data (SFT-e)", "After app-factory data (SFT-f)"]
    data = {
        "TestBench v0, 75 flows on 8 real web apps": [26.7, 34.7, 69.3],
        "Held-out factory apps, 36 apps × 5 seeds": [None, 28.3, 60.0],
    }
    for ax, (name, values) in zip(axes, data.items()):
        bars(ax, rows, values, [GRID, BLUE_LIGHT, BLUE])
        style(ax, "task success (%)")
        ax.set_xlim(0, 100)
        ax.set_title(name, loc="left", fontsize=10, color=INK)
    title(fig, "Training on generated apps doubled task success",
          "UI-Venus-1.5-2B fine-tuned with LoRA; the app-factory traces also teach it to say DONE")
    fig.subplots_adjust(left=0.24, right=0.98, top=0.76, bottom=0.15, wspace=0.08)
    save(fig, "progress.png")


EXPERIMENTS = [  # (label, TestBench run, factory run or None)
    ("Control: SFT-f + LoRA, trained in 4-bit", "local-fidelity-v4", "local-fidelity"),
    ("Train twice as long (1500 steps)", "local-fidelity-s1500", "local-fidelity-s1500"),
    ("Add factory v2 apps", "local-fv2", "local-fv2"),
    ("Self-training round 1", "local-rft1", None),
    ("Self-training round 2", "local-rft2", None),
    ("Self-training round 3", "local-rft3", None),
    ("Average of 5 adapters", "local-avg5", "local-avg5"),
    ("Never repeat a no-op action", "local-norepeat", "local-norepeat"),
    ("Reasoning loop, 6 passes", "local-loop-k6", None),
    ("SFT-f without adapter, full precision", "m-sftf", "m-sftf"),
]


def experiments() -> None:
    rows = [(label, testbench(tb), factory(fa) if fa else None) for label, tb, fa in EXPERIMENTS]
    fig, axes = plt.subplots(1, 2, figsize=(11, 5.2), sharey=True)
    for ax, column, name in (
        (axes[0], 1, "TestBench v1, 237 verifiable runs"),
        (axes[1], 2, "Held-out factory apps, 55 apps × 5 seeds (must stop)"),
    ):
        control = rows[0][column][0] * 100
        ax.axvline(control, color=INK_2, linewidth=1, linestyle=(0, (3, 3)))
        for i, row in enumerate(rows):
            result = row[column]
            if result is None:
                ax.text(control, i, "not run", va="center", ha="center", fontsize=9, color=INK_2,
                        bbox={"facecolor": SURFACE, "edgecolor": "none", "pad": 1})
                continue
            rate, low, high = (100 * v for v in result[:3])
            color = INK_2 if i == 0 else (BLUE if i == len(rows) - 1 else BLUE_LIGHT)
            ax.plot([low, high], [i, i], color=color, linewidth=2, solid_capstyle="round")
            ax.plot(rate, i, "o", markersize=8, color=color, markeredgecolor=SURFACE, markeredgewidth=2)
            ax.text(high + 1.2, i, f"{rate:.0f}%", va="center", fontsize=9, color=INK)
        ax.set_yticks(range(len(rows)), [r[0] for r in rows], color=INK, fontsize=10)
        ax.set_xlim(30, 90)
        ax.grid(axis="x", color=GRID, linewidth=1)
        ax.set_axisbelow(True)
        style(ax, "success (%), dot = rate, line = 95% interval")
        ax.set_title(name, loc="left", fontsize=10, color=INK)
    axes[0].invert_yaxis()  # shared y axis: once, or the second call flips it back
    title(fig, "Most ideas tie the control; full precision gives the largest TestBench gain",
          "Dashed line = control. Every run starts from the same SFT-f model; all but the last are 4-bit QLoRA on an 8 GB GPU")
    fig.subplots_adjust(left=0.27, right=0.98, top=0.82, bottom=0.11, wspace=0.08)
    save(fig, "experiments.png")


def precision() -> None:
    rows = [("4-bit (NF4)", "local-sft-f-nf4"), ("8-bit (LLM.int8)", "local-sft-f-int8"),
            ("bf16 (full precision)", "m-sftf")]
    results = [testbench(name) for _, name in rows]
    fig, ax = plt.subplots(figsize=(8, 3.2))
    y = range(len(rows))
    ax.barh(y, [100 * r[0] for r in results], height=0.6, color=[BLUE_LIGHT, BLUE_LIGHT, BLUE],
            edgecolor=SURFACE, linewidth=2)
    for i, (rate, low, high, _) in enumerate(results):
        ax.plot([100 * low, 100 * high], [i, i], color=INK, linewidth=1.5)
        ax.text(100 * high + 1.5, i, f"{100 * rate:.1f}%", va="center", fontsize=10, color=INK)
    ax.set_yticks(list(y), [label for label, _ in rows], color=INK, fontsize=10)
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    style(ax, "TestBench v1 success (%), line = 95% interval")
    title(fig, "4-bit weights trend lower on TestBench",
          f"Same SFT-f model, no adapter, {results[0][3]} verifiable runs. bf16 vs 4-bit, paired: +6.8 [−4.9, +16.7]")
    fig.subplots_adjust(left=0.22, right=0.97, top=0.75, bottom=0.17)
    save(fig, "precision.png")


def latency() -> None:
    """MiniWoB held-out, the same 38 episodes (docs/results.md, cloud models section)."""
    points = [
        ("Ours (SFT-d, local RTX 5060)", 0.12, 50, BLUE),
        ("Liquid d1.3-ultra (API)", 0.29, 68, ORANGE),
        ("Claude Haiku 5.5 (agent, incl. overhead)", 15, 84, AQUA),
    ]
    fig, ax = plt.subplots(figsize=(8, 4))
    for label, seconds, rate, color in points:
        ax.plot(seconds, rate, "o", markersize=11, color=color, markeredgecolor=SURFACE, markeredgewidth=2)
        ax.annotate(f"{label}\n{rate}%, {seconds:g} s/step", (seconds, rate), xytext=(10, -4),
                    textcoords="offset points", fontsize=9, color=INK, va="top")
    ax.set_xscale("log")
    ax.set_xlim(0.07, 100)
    ax.set_xticks([0.1, 0.3, 1, 3, 10, 30, 100], ["0.1", "0.3", "1", "3", "10", "30", "100"])
    ax.minorticks_off()
    ax.set_ylim(30, 100)
    ax.grid(color=GRID, linewidth=1)
    ax.set_axisbelow(True)
    style(ax, "seconds per step (log scale)", "episodes solved (%)")
    title(fig, "The target: Haiku-level success at local-model latency",
          "MiniWoB++ held-out tasks, the same 38 episodes, same screenshots, elements and action choices")
    fig.subplots_adjust(left=0.1, right=0.97, top=0.8, bottom=0.14)
    save(fig, "latency.png")


def training_speed() -> None:
    """H100, batch 16, LoRA r16 on UI-Venus-1.5-2B (speed tests, 2026-12-07)."""
    rows = [("Baseline (random batches, SDPA)", 2.55), ("Group batches by length", 1.62),
            ("+ FlashAttention-3", 1.28)]
    fig, ax = plt.subplots(figsize=(8, 2.9))
    bars(ax, [r[0] for r in rows], [r[1] for r in rows], [BLUE_LIGHT, BLUE_LIGHT, BLUE], fmt="{:.2f} s")
    ax.set_xlim(0, 3)
    style(ax, "seconds per training step (H100, batch 16)")
    title(fig, "Training steps run 2× faster",
          "Length-grouped batches cut padding from 51% to 28% of tokens; FlashAttention-3 matches SDPA's loss")
    fig.subplots_adjust(left=0.3, right=0.97, top=0.74, bottom=0.18)
    save(fig, "training_speed.png")


def bugs() -> None:
    """TestBench's 211 bugged runs: what catches an injected bug (bench/results/oracle.summary.json)."""
    summary = json.loads(Path("bench/results/oracle.summary.json").read_text())
    rows = [("Browser telemetry only\n(console errors, failed requests)", summary["telemetry-only baseline"]),
            ("A driver that completes every flow,\nplus the flow checks", summary["policy: oracle"])]
    fig, ax = plt.subplots(figsize=(8, 2.9))
    bars(ax, [label for label, _ in rows], [100 * r["recall"] for _, r in rows], [BLUE_LIGHT, BLUE])
    ax.set_xlim(0, 100)
    style(ax, f"bugged runs caught (%), {rows[0][1]['bugged_runs']} runs; no false alarms on {rows[0][1]['clean_runs']} clean runs")
    title(fig, "Bug finding is only as good as the driver",
          "TestBench, 102 injected bugs in 8 real apps. Our model completes 67% of clean flows today")
    fig.subplots_adjust(left=0.33, right=0.97, top=0.74, bottom=0.2)
    save(fig, "bugs.png")


def hybrid() -> None:
    """MiniWoB held-out, 20 tasks x 5 seeds (docs/results.md: held-out tasks, cloud models)."""
    rows = ["Fast path only\n(2B, one pass per step)", "Fast path + 27B reasoning\non uncertain steps (about half)"]
    fig, ax = plt.subplots(figsize=(8, 2.9))
    bars(ax, rows, [48, 64], [BLUE_LIGHT, BLUE])
    ax.set_xlim(0, 100)
    style(ax, "episodes solved (%), MiniWoB++ held-out tasks, 100 episodes")
    title(fig, "Reasoning on the steps the fast path is unsure of adds 16 points",
          "The 2B model's confidence finds its own errors (AUROC 0.88); its own reasoning is too weak to fix them yet")
    fig.subplots_adjust(left=0.33, right=0.97, top=0.74, bottom=0.2)
    save(fig, "hybrid.png")


def main() -> None:
    plt.rcParams["font.family"] = "DejaVu Sans"
    progress()
    experiments()
    if (TESTBENCH / "local-sft-f-nf4-clean.jsonl").exists():
        precision()
    latency()
    hybrid()
    bugs()
    training_speed()


if __name__ == "__main__":
    main()
