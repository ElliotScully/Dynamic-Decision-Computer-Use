"""S1: train the TokenScorer by self-distillation against the frozen full-token backbone.

Each step runs `distill_forward` (teacher on full tokens, student on Gumbel-sigmoid
soft-pruned tokens) on decide-prompt inputs. Only the scorer trains. The Gumbel
temperature anneals exponentially from `temp_start` to `temp_end`, moving the soft
mask toward the hard top-k used at inference. Validation uses the hard path
(`compress_inputs`) and reports decide-readout agreement with the full model.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import time
from dataclasses import dataclass
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from ddcu.screen_tokenizer.distill import DistillConfig, default_target_mask, distill_forward
from ddcu.screen_tokenizer.pruner import KeepPolicy, TokenScorer
from ddcu.train.checkpoint import save_scorer
from ddcu.train.data import make_loader, to_device
from ddcu.train.evaluate import evaluate
from ddcu.train.model import load_frozen


@dataclass
class S1Config:
    model_id: str = "Qwen/Qwen3-VL-2B-Instruct"
    tiny: bool = False  # tiny random backbone (CPU wiring checks)
    device: str = "cuda"
    data_dir: Path = Path("data/screens")
    out_dir: Path = Path("checkpoints/s1/run")
    steps: int = 1000
    batch_size: int = 4
    grad_accum: int = 1
    lr: float = 1e-3
    weight_decay: float = 0.01
    token_weight: float = 0.05  # lambda on the mean keep probability
    hidden_weight: float = 0.0
    hidden_layer: int = -1
    temp_start: float = 1.0
    temp_end: float = 0.1
    max_targets: int = 64  # KL positions per sample (the "Answer:" position is always one); 0 = all
    scorer_inner: int = 256
    keep_ratio: float = 0.33  # validation keep policy
    keep_threshold: float | None = None
    grad_checkpointing: bool = False
    train_limit: int | None = None
    val_limit: int | None = 200
    eval_every: int = 200
    log_every: int = 10
    num_workers: int = 2
    seed: int = 0


def parse_config(argv: list[str] | None = None) -> S1Config:
    """Every S1Config field as a flag (underscores -> dashes); bools get --x / --no-x."""
    parser = argparse.ArgumentParser(description="S1 screen-tokenizer distillation")
    for field in dataclasses.fields(S1Config):
        flag = "--" + field.name.replace("_", "-")
        if field.type == "bool":
            parser.add_argument(flag, action=argparse.BooleanOptionalAction, default=field.default)
            continue
        base = field.type.split("|")[0].strip()  # "float | None" -> "float"
        convert = {"int": int, "float": float, "str": str, "Path": Path}[base]
        parser.add_argument(flag, type=convert, default=field.default)
    return S1Config(**vars(parser.parse_args(argv)))


def temperature(config: S1Config, step: int) -> float:
    """Exponential anneal from temp_start (step 0) to temp_end (last step)."""
    frac = step / max(config.steps - 1, 1)
    return config.temp_start * (config.temp_end / config.temp_start) ** frac


def sample_targets(batch: dict, max_targets: int, generator: torch.Generator) -> torch.Tensor:
    """KL positions: up to `max_targets` text positions after the image, always including the last.

    The last position is "Answer:", where the decide head reads its label distribution.
    Subsampling bounds the size of the full-vocabulary logits.
    """
    mask = default_target_mask(batch["mm_token_type_ids"], batch["attention_mask"])
    if max_targets <= 0:
        return mask
    out = torch.zeros_like(mask)
    for b, row in enumerate(mask):
        idx = row.nonzero().flatten()
        pick = torch.randperm(idx.numel() - 1, generator=generator)[: max_targets - 1].to(idx.device)
        out[b, idx[pick]] = True
        out[b, idx[-1]] = True
    return out


def _forever(loader: DataLoader):
    while True:
        yield from loader


def _log(record: dict, metrics_file) -> None:
    print(json.dumps(record), flush=True)
    metrics_file.write(json.dumps(record) + "\n")
    metrics_file.flush()


def train(config: S1Config) -> TokenScorer:
    torch.manual_seed(config.seed)
    model, processor = load_frozen(config.model_id, config.device, config.tiny)
    if config.grad_checkpointing:
        model.activation_checkpointing_enable({"use_reentrant": False})
        model.train()  # HF only checkpoints in training mode; Qwen3-VL has no dropout, so outputs are unchanged

    scorer = TokenScorer(model.config.text_config.hidden_size, config.scorer_inner).to(config.device)
    optimizer = torch.optim.AdamW(scorer.parameters(), lr=config.lr, weight_decay=config.weight_decay)
    distill = DistillConfig(
        token_weight=config.token_weight, hidden_weight=config.hidden_weight, hidden_layer=config.hidden_layer
    )
    policy = KeepPolicy(ratio=config.keep_ratio, threshold=config.keep_threshold)
    train_loader = make_loader(
        config.data_dir / "train", processor, config.batch_size, True, config.train_limit, config.num_workers
    )
    val_loader = make_loader(config.data_dir / "val", processor, config.batch_size, False, config.val_limit, config.num_workers)
    batches = _forever(train_loader)
    generator = torch.Generator().manual_seed(config.seed)
    device, dtype = config.device, model.dtype

    def validate(step: int) -> None:
        val = evaluate(model, scorer, (to_device(b, device, dtype) for b in val_loader), policy)
        _log({"step": step, "split": "val", **val}, metrics_file)
        save_scorer(config.out_dir / f"scorer_step{step}.pt", scorer, step, config)

    config.out_dir.mkdir(parents=True, exist_ok=True)
    print(f"train {len(train_loader.dataset)} / val {len(val_loader.dataset)} observations -> {config.out_dir}")
    with open(config.out_dir / "metrics.jsonl", "a") as metrics_file:
        validate(0)
        start = time.perf_counter()
        for step in range(1, config.steps + 1):
            distill.temperature = temperature(config, step - 1)
            optimizer.zero_grad(set_to_none=True)
            sums: dict[str, float] = {}
            for _ in range(config.grad_accum):
                batch = to_device(next(batches), device, dtype)
                targets = sample_targets(batch, config.max_targets, generator)
                loss, stats = distill_forward(model, scorer, batch, distill, targets)
                (loss / config.grad_accum).backward()
                for key, value in stats.items():
                    sums[key] = sums.get(key, 0.0) + value / config.grad_accum
            torch.nn.utils.clip_grad_norm_(scorer.parameters(), 1.0)
            optimizer.step()

            if step % config.log_every == 0 or step == config.steps:
                record = {"step": step, "split": "train", "temperature": distill.temperature, **sums,
                          "sec_per_step": (time.perf_counter() - start) / step}
                if torch.cuda.is_available() and device.startswith("cuda"):
                    record["max_mem_gib"] = torch.cuda.max_memory_allocated() / 2**30
                _log(record, metrics_file)
            if step % config.eval_every == 0 or step == config.steps:
                validate(step)
    save_scorer(config.out_dir / "scorer_last.pt", scorer, config.steps, config)
    return scorer
