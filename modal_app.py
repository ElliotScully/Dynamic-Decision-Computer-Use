"""Modal jobs for S1 (screen-tokenizer distillation), S2 (GUI mid-training), S3 (SFT) and S5 (RL). See docs/training.md.

    uv run modal run modal_app.py::doctor                       # GPU + headless Chrome check
    uv run modal run modal_app.py::upload                       # data/screens -> volume
    uv run modal run modal_app.py::train --run s1-a --flags "--steps 2000 --batch-size 8"
    uv run modal run modal_app.py::evaluate --run s1-a --keep-ratio 0.33
    uv run modal volume get ddcu checkpoints/s1/s1-a checkpoints/s1/
    uv run modal run modal_app.py::s2 --run s2-a --flags "--steps 2000 --batch-size 8"
    uv run modal run modal_app.py::upload_traces                # teacher + self traces -> volume
    uv run modal run modal_app.py::sft --run sft-a --flags "--steps 1500 --batch-size 4 --grad-accum 4"
    uv run modal run modal_app.py::rl --run rl-a --flags "--model-id checkpoints/merged/sft-a --updates 100"

One Volume ("ddcu") holds the HF cache, the collected screens and the checkpoints,
so the model downloads once and checkpoints outlive the containers.
"""

import shlex

import modal

VOL = "/vol"
DEFAULT_GPU = "H100"  # measured cheapest per SFT run: ~2x A100 speed at 1.6x the price (docs/results.md)
TRAIN_CPUS = 8  # the default single core starves the GPU on image preprocessing

volume = modal.Volume.from_name("ddcu", create_if_missing=True)
deps = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_sync()  # pyproject.toml + uv.lock, CUDA 13.0 torch wheels
    .env({"HF_HOME": f"{VOL}/hf", "TOKENIZERS_PARALLELISM": "false", "DDCU_GPU_FRACTION": "1", "DDCU_BROWSER_SLOTS": "64", "DDCU_MIN_FREE_MB": "0"})
)
image = deps.add_local_python_source("ddcu").add_local_dir("scripts", remote_path="/root/scripts")
# Chrome's shared libraries, for MiniWoB rollouts (RL, harvesting) in a container.
# selenium-manager downloads Chrome-for-testing itself at first launch.
browser_image = deps.apt_install(
    "libnss3", "libatk1.0-0", "libatk-bridge2.0-0", "libcups2", "libdrm2", "libxkbcommon0",
    "libxcomposite1", "libxdamage1", "libxfixes3", "libxrandr2", "libgbm1", "libasound2",
    "libpango-1.0-0", "libcairo2", "fonts-liberation",
).add_local_python_source("ddcu").add_local_dir("scripts", remote_path="/root/scripts").add_local_dir("apps", remote_path="/root/apps")
# TestBench (scripts/run_testbench.py): apps, flows and bugs; not the untrusted upstream downloads.
browser_image = browser_image.add_local_dir("bench", remote_path="/root/bench", ignore=["**/upstream/**", "results/**"])
app = modal.App("ddcu-s1", image=image)


@app.function(gpu=DEFAULT_GPU, cpu=TRAIN_CPUS, volumes={VOL: volume}, timeout=6 * 3600)
def train_s1(flags: list[str], run: str) -> None:
    from ddcu.train.s1 import parse_config, train

    out_dir = f"{VOL}/checkpoints/s1/{run}"
    config = parse_config([*flags, "--data-dir", f"{VOL}/data/screens", "--out-dir", out_dir])
    try:
        train(config)
    finally:
        volume.commit()


@app.function(gpu=DEFAULT_GPU, cpu=TRAIN_CPUS, volumes={VOL: volume}, timeout=6 * 3600)
def train_s2(flags: list[str], run: str) -> None:
    import os

    from ddcu.train.s2 import parse_config, train

    os.chdir(VOL)  # relative paths (--real-dir, manifest image paths) resolve on the volume

    out_dir = f"{VOL}/checkpoints/s2/{run}"
    config = parse_config([*flags, "--data-dir", f"{VOL}/data/screens", "--out-dir", out_dir])
    try:
        train(config, on_save=volume.commit)
    finally:
        volume.commit()


@app.function(gpu=DEFAULT_GPU, cpu=TRAIN_CPUS, volumes={VOL: volume}, timeout=3600)
def eval_s1(run: str, checkpoint: str, keep_ratio: float, keep_threshold: float | None, batch_size: int) -> dict:
    import json
    from pathlib import Path

    from ddcu.screen_tokenizer.pruner import KeepPolicy
    from ddcu.train.evaluate import evaluate_checkpoint

    run_dir = Path(f"{VOL}/checkpoints/s1/{run}")
    results = evaluate_checkpoint(
        run_dir / checkpoint,
        Path(f"{VOL}/data/screens/val"),
        KeepPolicy(ratio=keep_ratio, threshold=keep_threshold),
        batch_size=batch_size,
    )
    policy = f"t{keep_threshold}" if keep_threshold is not None else f"r{keep_ratio}"
    (run_dir / f"eval_{Path(checkpoint).stem}_{policy}.json").write_text(json.dumps(results, indent=2))
    volume.commit()
    return results


@app.local_entrypoint()
def upload(src: str = "data/screens") -> None:
    with volume.batch_upload(force=True) as batch:
        batch.put_directory(src, "/data/screens")
    print(f"uploaded {src} to volume ddcu:/data/screens")


@app.local_entrypoint()
def train(run: str = "run", flags: str = "", gpu: str = DEFAULT_GPU) -> None:
    """`flags` are scripts/train_s1.py flags; data and output paths are set to the volume."""
    train_s1.with_options(gpu=gpu).remote(shlex.split(flags), run)


@app.local_entrypoint()
def s2(run: str = "run", flags: str = "", gpu: str = DEFAULT_GPU, spawn: bool = False) -> None:
    """`flags` are scripts/train_s2.py flags; data and output paths are set to the volume."""
    fn = train_s2.with_options(gpu=gpu)
    if spawn:  # outlives this client; watch the run dir on the volume
        print(f"spawned {run}: {fn.spawn(shlex.split(flags), run).object_id}")
    else:
        fn.remote(shlex.split(flags), run)


@app.local_entrypoint()
def evaluate(
    run: str = "run",
    checkpoint: str = "scorer_last.pt",
    keep_ratio: float = 0.33,
    keep_threshold: float = 0.0,  # > 0 switches to the adaptive threshold policy
    batch_size: int = 8,
    gpu: str = DEFAULT_GPU,
) -> None:
    import json

    threshold = keep_threshold if keep_threshold > 0 else None
    results = eval_s1.with_options(gpu=gpu).remote(run, checkpoint, keep_ratio, threshold, batch_size)
    print(json.dumps(results, indent=2))


# --- S3 SFT ------------------------------------------------------------------
# Trace records keep screenshot paths relative to the repo root (data/...), so the
# same layout under /vol resolves with --data-root /vol. The run works in /vol, so
# relative flags (--scorer checkpoints/s1/s1-sft-a/scorer_last.pt) resolve on the volume.
SFT_DATA = [
    "data/teacher/sessions", "data/teacher/sessions_v2", "data/self/sessions",
    "data/teacher/traces.jsonl", "data/self/traces.jsonl",
    # v2-prompt training sets with held-out tasks removed (see docs/results.md)
    "data/teacher/traces_v2_train.jsonl", "data/teacher/traces_v1_valid_train.jsonl",
    "data/self/traces_v1_valid_train.jsonl",
    # real-world steps and native-grounding replay (S2 uploads the OS-Atlas images)
    "data/mind2web/train.jsonl", "data/mind2web/screens/train", "data/replay",
    # SFT-e: hindsight subgoals + planner records, ranker-picked hard negatives
    "data/subgoals", "data/mind2web/train_hard.jsonl",
    # SFT-f: app-factory oracle traces (screenshots are harvested straight onto the volume)
    "data/factory/traces_train.jsonl",
]


@app.function(gpu=DEFAULT_GPU, cpu=TRAIN_CPUS, volumes={VOL: volume}, timeout=6 * 3600)
def train_sft(flags: list[str], run: str) -> None:
    import os

    from ddcu.train.sft import parse_config, train

    os.chdir(VOL)
    # Relative --traces paths resolve on the volume (cwd); default to the v1 files.
    traces = [] if "--traces" in flags else ["--traces", "data/teacher/traces.jsonl", "data/self/traces.jsonl"]
    config = parse_config([*flags, *traces, "--data-root", VOL,
                           "--out-dir", f"{VOL}/checkpoints/sft/{run}"])
    try:
        train(config, on_save=volume.commit)
    finally:
        volume.commit()


@app.local_entrypoint()
def upload_paths(listing: str) -> None:
    """Files and directories named in `listing` (one repo-relative path per line) -> the same
    paths on the volume."""
    from pathlib import Path

    paths = [Path(line) for line in Path(listing).read_text().split() if line]
    with volume.batch_upload(force=True) as batch:
        for path in paths:
            (batch.put_directory if path.is_dir() else batch.put_file)(str(path), f"/{path}")
    print(f"uploaded {len(paths)} paths")


@app.local_entrypoint()
def upload_traces() -> None:
    """Teacher + self sessions (screenshots) and their traces.jsonl -> volume, same relative paths."""
    from pathlib import Path

    with volume.batch_upload(force=True) as batch:
        for path in map(Path, SFT_DATA):
            if path.is_dir():
                batch.put_directory(str(path), f"/{path}")
            elif path.exists():
                batch.put_file(str(path), f"/{path}")
            else:
                print(f"skipping missing {path}")
    print("uploaded SFT data to volume ddcu:/data")


@app.local_entrypoint()
def sft(run: str = "run", flags: str = "", gpu: str = DEFAULT_GPU, spawn: bool = False, timeout: int = 6 * 3600,
        cpu: int = TRAIN_CPUS) -> None:
    """`flags` are scripts/train_sft.py flags; traces, data root and output are set to the volume.
    `timeout` (seconds) caps the run; a capped run keeps its last periodic checkpoint."""
    fn = train_sft.with_options(gpu=gpu, timeout=timeout, cpu=cpu)
    if spawn:  # outlives this client; watch the run dir on the volume
        print(f"spawned {run}: {fn.spawn(shlex.split(flags), run).object_id}")
    else:
        fn.remote(shlex.split(flags), run)


# --- S5 RL -------------------------------------------------------------------
# Rollouts need the GPU and headless Chrome in one container, hence browser_image.
# The run works in /vol, so relative flags (--model-id checkpoints/merged/sft-a,
# --gate checkpoints/gate/sft-a/gate.json) resolve on the volume and the saved
# rl_config.json paths also work locally after `modal volume get`.
RL_GPU = "A10"  # cheapest per RL update measured (A10 < L40S < L4 < H100); RL uses ~5 GB and waits on Chrome + Python, see docs/results.md


@app.function(image=browser_image, gpu=RL_GPU, cpu=TRAIN_CPUS, volumes={VOL: volume}, timeout=12 * 3600)
def train_rl(flags: list[str], run: str) -> None:
    import os

    from ddcu.rl.config import parse_config
    from ddcu.rl.train import train

    os.chdir(VOL)
    config = parse_config([*flags, "--out-dir", f"checkpoints/rl/{run}"])
    try:
        train(config, on_save=volume.commit)
    finally:
        volume.commit()


@app.local_entrypoint()
def rl(run: str = "run", flags: str = "", gpu: str = RL_GPU) -> None:
    """`flags` are scripts/train_rl.py flags; paths are relative to the volume root."""
    # spawn, not remote: the run must outlive this client (a `.remote()` call dies with
    # it even under `modal run --detach`). Progress: checkpoints/rl/<run>/metrics.jsonl.
    call = train_rl.with_options(gpu=gpu).spawn(shlex.split(flags), run)
    print(f"spawned RL run {run}: function call {call.object_id}")


@app.function(gpu="T4", timeout=600)
def gpu_check() -> dict:
    import torch

    x = torch.randn(1024, 1024, device="cuda")
    return {"torch": torch.__version__, "device": torch.cuda.get_device_name(),
            "matmul_ok": bool(torch.isfinite(x @ x).all())}


@app.function(image=browser_image, timeout=600)
def browser_check() -> dict:
    from ddcu.env.miniwob_env import MiniWoBEnv

    with MiniWoBEnv() as env:
        obs = env.reset("click-button", 0)
    return {"task": obs.task, "candidates": len(obs.candidates), "screenshot": obs.screenshot.size}


@app.local_entrypoint()
def doctor() -> None:
    print("gpu:", gpu_check.remote())
    print("browser:", browser_check.remote())


def _run_script(script: str, args: list[str]) -> None:
    """Run scripts/<script> with the volume as working directory, so the repo's
    relative paths (data/..., checkpoints/...) resolve to the uploaded copies."""
    import subprocess
    import sys

    try:
        subprocess.run([sys.executable, f"/root/scripts/{script}", *args], cwd=VOL, check=True)
    finally:
        volume.commit()


@app.function(gpu=DEFAULT_GPU, cpu=TRAIN_CPUS, volumes={VOL: volume}, timeout=6 * 3600)
def run_script_remote(script: str, args: list[str]) -> None:
    _run_script(script, args)


# The same with headless Chrome: MiniWoB evals (scripts/run_baseline.py) off the shared local GPU.
@app.function(image=browser_image, gpu=RL_GPU, cpu=TRAIN_CPUS, volumes={VOL: volume}, timeout=6 * 3600)
def run_browser_script_remote(script: str, args: list[str]) -> None:
    _run_script(script, args)


@app.local_entrypoint()
def script(name: str, args: str = "", gpu: str = DEFAULT_GPU, browser: bool = False) -> None:
    """uv run modal run modal_app.py::script --name gate_label.py --args "--split all ..."
    --browser runs it in the Chrome image (MiniWoB rollouts); --gpu none runs on CPU only."""
    fn = run_browser_script_remote if browser else run_script_remote
    fn.with_options(gpu=None if gpu == "none" else gpu).remote(name, shlex.split(args))


# --- Evaluation: held-out factory (v1 + v2, must stop) and TestBench clean, one container ----------
EVAL_GPU = "L4"  # the model is idle most of the time while 8 browsers act; see docs/results.md
EVAL_CPUS = 16  # one Chrome per core, plus the model's host side


@app.function(image=browser_image, gpu=EVAL_GPU, cpu=EVAL_CPUS, memory=32768, volumes={VOL: volume}, timeout=3 * 3600)
def evaluate_remote(name: str, model_flags: list[str], factory_policy: str, factory_flags: list[str],
                    testbench_flags: list[str], heldout: list[str], heldout_v2: list[str], workers: int,
                    only_tasks: list[str] | None = None, only_out: str = "") -> None:
    """runs/factory/<name>, runs/factory-v2/<name>, runs/testbench/<name>-clean.jsonl on the volume;
    with `only_tasks`, just those factory tasks into <only_out>/<name>."""
    factory = ["--policy", factory_policy, *model_flags, *factory_flags, "--seeds", "5", "--max-steps", "12",
               "--workers", str(workers), "--must-stop"]
    if only_tasks:
        _run_script("run_baseline.py", [*factory, "--tasks", *only_tasks, "--out", f"{only_out}/{name}"])
        return
    _run_script("run_baseline.py", [*factory, "--tasks", *heldout, "--out", f"runs/factory/{name}"])
    _run_script("run_baseline.py", [*factory, "--tasks", *heldout_v2, "--out", f"runs/factory-v2/{name}"])
    _run_script("run_testbench.py", ["--policy", "model", *model_flags, *testbench_flags, "--bugs", "none",
                                     "--workers", str(workers), "--out", f"runs/testbench/{name}-clean.jsonl"])


@app.local_entrypoint()
def evaluate_model(name: str, model_flags: str, factory_policy: str = "decide", factory_flags: str = "",
                   testbench_flags: str = "", workers: int = 8, gpu: str = EVAL_GPU, tasks_file: str = "",
                   out: str = "runs/factory-only") -> None:
    """uv run modal run --detach modal_app.py::evaluate_model --name clean-bf16 \\
        --model-flags "--model-id checkpoints/merged/sft-f-venus --adapter checkpoints/sft/clean-bf16/step1500"
    Then: modal volume get ddcu runs/factory/<name> runs/factory/ (and factory-v2, testbench)."""
    from pathlib import Path

    heldout = Path("ops/factory_heldout.txt").read_text().split()
    heldout_v2 = Path("ops/factory_v2_heldout.txt").read_text().split()
    heldout_v2 = [t if t.startswith("factory/") else f"factory/{t}" for t in heldout_v2]
    only = [t if t.startswith("factory/") else f"factory/{t}" for t in Path(tasks_file).read_text().split()] if tasks_file else None
    call = evaluate_remote.with_options(gpu=gpu).spawn(
        name, shlex.split(model_flags), factory_policy, shlex.split(factory_flags), shlex.split(testbench_flags),
        heldout, heldout_v2, workers, only, out)
    print(f"spawned eval {name}: {call.object_id}")
