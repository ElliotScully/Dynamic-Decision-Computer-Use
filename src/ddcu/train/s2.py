"""S2: GUI mid-training with LoRA on the LLM plus the Box and world-model heads.

Each micro-batch comes from one task (grounding, parsing, world model, and optionally
real-screen grounding from `real_dir`), drawn with the `mix_*` probabilities; `grad_accum` micro-batches make one optimizer step. The
vision tower and all backbone weights stay frozen. Validation runs every task on the
val split; each validation saves the adapter and heads to <out_dir>/step<N> and the
optimizer state to <out_dir>/trainer_state.pt. A run whose out dir already has that state
resumes from it (a preempted Modal call restarts from scratch); --no-resume starts fresh.
"""

from __future__ import annotations

import argparse
import dataclasses
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import torch

from ddcu.model.backbone import PIXELS_PER_VISUAL_TOKEN
from ddcu.train.checkpoint import load_trainer_state, restore_training, save_trainer_state, trim_metrics
from ddcu.train.s1 import _log
from ddcu.train.s2_data import ManifestGroundingDataset, make_datasets, make_loader, mixed_batches, to_device
from ddcu.train.s2_model import load_s2_model, make_heads, save_s2, task_forward


@dataclass
class S2Config:
    model_id: str = "Qwen/Qwen3-VL-2B-Instruct"
    tiny: bool = False  # tiny random backbone (CPU wiring checks)
    device: str = "cuda"
    data_dir: Path = Path("data/screens")
    out_dir: Path = Path("checkpoints/s2/run")
    steps: int = 2000
    batch_size: int = 4
    grad_accum: int = 2
    lr: float = 1e-4  # LoRA
    head_lr: float = 1e-3
    weight_decay: float = 0.0
    lora_rank: int = 16
    lora_alpha: int = 32
    mix_grounding: float = 0.5  # probability that a micro-batch is from each task
    mix_parsing: float = 0.3
    mix_world_model: float = 0.2
    # Real-screen grounding: a dir with train.jsonl / val.jsonl grounding manifests
    # (scripts/prepare_grounding.py); used only when mix_real_grounding > 0.
    real_dir: Path | None = None
    mix_real_grounding: float = 0.0
    max_visual_tokens: int = 1024  # processor resize cap; only real screens are big enough to reach it
    offset_weight: float = 1.0  # L1 offset term in the grounding loss
    wm_weight: float = 1.0  # multiplier on the world-model MSE
    max_parse_tokens: int = 512  # element-list answer tokens kept per screen
    grad_checkpointing: bool = False
    train_limit: int | None = None  # observation files per split
    val_limit: int | None = 200
    eval_every: int = 250
    log_every: int = 10
    num_workers: int = 2
    seed: int = 0
    resume: bool = True  # continue from <out_dir>/trainer_state.pt when it exists

    def mix(self) -> dict[str, float]:
        return {"grounding": self.mix_grounding, "parsing": self.mix_parsing, "world_model": self.mix_world_model,
                "real_grounding": self.mix_real_grounding}


def parse_config(argv: list[str] | None = None) -> S2Config:
    """Every S2Config field as a flag (underscores -> dashes); bools get --x / --no-x."""
    parser = argparse.ArgumentParser(description="S2 GUI mid-training")
    for field in dataclasses.fields(S2Config):
        flag = "--" + field.name.replace("_", "-")
        if field.type == "bool":
            parser.add_argument(flag, action=argparse.BooleanOptionalAction, default=field.default)
            continue
        base = field.type.split("|")[0].strip()
        convert = {"int": int, "float": float, "str": str, "Path": Path}[base]
        parser.add_argument(flag, type=convert, default=field.default)
    return S2Config(**vars(parser.parse_args(argv)))


@torch.no_grad()
def evaluate(model, heads, loaders: dict, device: str, dtype, offset_weight: float = 1.0, wm_weight: float = 1.0) -> dict:
    """Per task, stats averaged over its val loader, weighted by batch size: {"grounding/point_acc": ...}."""
    was_training = model.training
    model.eval(), heads.eval()
    out = {}
    for task, loader in loaders.items():
        totals, n = {}, 0
        for batch in loader:
            batch = to_device(batch, device, dtype)
            size = batch["input_ids"].shape[0]
            _, stats = task_forward(task, model, heads, batch, offset_weight, wm_weight)
            for key, value in stats.items():
                totals[key] = totals.get(key, 0.0) + value * size
            n += size
        out.update({f"{task}/{k}": v / max(n, 1) for k, v in totals.items()})
        out[f"{task}/n"] = n
    model.train(was_training), heads.train(was_training)
    return out


def train(config: S2Config, on_save: Callable[[], None] | None = None):
    """`on_save` runs after every periodic checkpoint (e.g. a Modal volume commit)."""
    torch.manual_seed(config.seed)
    model, processor = load_s2_model(
        config.model_id, config.device, config.tiny, config.lora_rank, config.lora_alpha, config.grad_checkpointing,
        config.max_visual_tokens * PIXELS_PER_VISUAL_TOKEN,
    )
    model.train()  # HF checkpoints only in training mode; Qwen3-VL has no dropout and LoRA dropout is 0
    heads = make_heads(model).to(config.device)
    optimizer = torch.optim.AdamW(
        [
            {"params": [p for p in model.parameters() if p.requires_grad], "lr": config.lr},
            {"params": heads.parameters(), "lr": config.head_lr},
        ],
        weight_decay=config.weight_decay,
    )
    state = load_trainer_state(config.out_dir) if config.resume else None
    first_step = 0
    if state:
        first_step = state["step"]
        checkpoint = config.out_dir / f"step{first_step}"
        restore_training(state, model, checkpoint / "adapter", optimizer)
        heads.load_state_dict(torch.load(checkpoint / "heads.pt", map_location=config.device, weights_only=True)["state_dict"])
        trim_metrics(config.out_dir / "metrics.jsonl", first_step)
        torch.manual_seed(config.seed + first_step)  # a fresh data order instead of replaying the first batches
        print(f"resuming from {checkpoint}")
    train_sets = make_datasets(config.data_dir / "train", processor, True, config.train_limit, config.max_parse_tokens)
    val_sets = make_datasets(config.data_dir / "val", processor, False, config.val_limit, config.max_parse_tokens)
    if config.real_dir is not None and config.mix_real_grounding > 0:
        train_sets["real_grounding"] = ManifestGroundingDataset(config.real_dir / "train.jsonl", processor, config.train_limit)
        val_sets["real_grounding"] = ManifestGroundingDataset(config.real_dir / "val.jsonl", processor, config.val_limit)
    train_loaders = {t: make_loader(d, processor, config.batch_size, True, config.num_workers) for t, d in train_sets.items()}
    val_loaders = {t: make_loader(d, processor, config.batch_size, False, config.num_workers) for t, d in val_sets.items()}
    batches = mixed_batches(train_loaders, config.mix(), config.seed + first_step)
    device, dtype = config.device, base_dtype(model)
    trainable = [p for group in optimizer.param_groups for p in group["params"]]

    def validate(step: int) -> None:
        _log({"step": step, "split": "val", **evaluate(model, heads, val_loaders, device, dtype,
                                                       config.offset_weight, config.wm_weight)}, metrics_file)
        save_s2(config.out_dir / f"step{step}", model, heads, step, config)
        save_trainer_state(config.out_dir, step, optimizer)
        if on_save:
            on_save()

    config.out_dir.mkdir(parents=True, exist_ok=True)
    sizes = {t: (len(train_sets[t]), len(val_sets[t])) for t in train_sets}
    print(f"train/val examples per task: {sizes} -> {config.out_dir}")
    with open(config.out_dir / "metrics.jsonl", "a") as metrics_file:
        if not state:
            validate(0)
        start = time.perf_counter()
        sums, counts = {}, {}
        for step in range(first_step + 1, config.steps + 1):
            optimizer.zero_grad(set_to_none=True)
            for _ in range(config.grad_accum):
                task, batch = next(batches)
                loss, stats = task_forward(task, model, heads, to_device(batch, device, dtype),
                                           config.offset_weight, config.wm_weight)
                (loss / config.grad_accum).backward()
                counts[task] = counts.get(task, 0) + 1
                for key, value in stats.items():
                    sums[f"{task}/{key}"] = sums.get(f"{task}/{key}", 0.0) + value
            grad_norm = torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            optimizer.step()

            if step % config.log_every == 0 or step == config.steps:
                means = {k: v / counts[k.split("/")[0]] for k, v in sums.items()}
                record = {"step": step, "split": "train", **means, "grad_norm": float(grad_norm),
                          "sec_per_step": (time.perf_counter() - start) / (step - first_step)}
                if torch.cuda.is_available() and device.startswith("cuda"):
                    record["max_mem_gib"] = torch.cuda.max_memory_allocated() / 2**30
                _log(record, metrics_file)
                sums, counts = {}, {}
            if step % config.eval_every == 0 or step == config.steps:
                validate(step)
    save_s2(config.out_dir / "last", model, heads, config.steps, config)
    return model, heads


def base_dtype(model) -> torch.dtype:
    """Backbone weight dtype (LoRA weights may be fp32 on a bf16 backbone)."""
    return model.get_input_embeddings().weight.dtype
