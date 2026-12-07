"""S5 RL settings; every field is a scripts/train_rl.py flag (underscores -> dashes)."""

from __future__ import annotations

import argparse
import dataclasses
from dataclasses import dataclass, field
from pathlib import Path

from ddcu.env.tasks import TRAIN_TASKS


@dataclass
class RLConfig:
    # Policy: a full model dir (e.g. checkpoints/merged/sft-a), optionally with an SFT
    # adapter merged on load; RL trains a fresh LoRA on top and uses the model without
    # it as the KL reference.
    model_id: str = "checkpoints/merged/sft-a"
    adapter: str | None = None
    gate: str | None = None  # S4 gate.json: the router's prior (see ddcu.rl.router)
    init_reason_prob: float = 0.1  # router prior without a gate
    # Rollouts reason with probability max(router p, this), so the reason path keeps
    # getting trained even when the router prefers decide; the router loss is
    # importance-weighted back to its own distribution.
    min_reason_prob: float = 0.0
    device: str = "cuda"
    out_dir: Path = Path("checkpoints/rl/run")

    # Rollouts: each update runs `groups` (task, seed) pairs, `group_size` episodes each.
    tasks: list[str] = field(default_factory=lambda: list(TRAIN_TASKS))  # never held-out tasks
    seed_pool: int = 1000  # training seeds are 0..seed_pool-1; evaluation uses 1000+
    groups: int = 2
    group_size: int = 4  # also the number of browsers stepping in parallel
    max_steps: int = 10
    max_new_tokens: int = 256
    decide_temperature: float = 1.0  # sampling temperature of the decide label distribution
    reason_temperature: float = 1.0  # sampling temperature of the CoT

    # Reward = success * (1 - token_cost * generated tokens - step_cost * steps).
    token_cost: float = 2e-4  # a 150-token reasoning step costs 0.03
    step_cost: float = 0.01
    scale_by_std: bool = False  # GRPO's advantage / group std (off: token costs would be blown up)

    # Optimisation: one on-policy gradient step per update.
    updates: int = 100
    lr: float = 1e-5
    router_lr: float = 1e-3
    kl_coef: float = 0.05
    max_grad_norm: float = 1.0
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.0  # rollouts run without dropout, so training must too
    grad_checkpointing: bool = True
    save_every: int = 25
    seed: int = 0


def parse_config(argv: list[str] | None = None) -> RLConfig:
    """Every RLConfig field as a flag; bools get --x / --no-x, lists take several values."""
    parser = argparse.ArgumentParser(description="S5 GRPO-style RL in MiniWoB++")
    for f in dataclasses.fields(RLConfig):
        flag = "--" + f.name.replace("_", "-")
        if f.type == "bool":
            parser.add_argument(flag, action=argparse.BooleanOptionalAction, default=f.default)
        elif f.type == "list[str]":
            parser.add_argument(flag, nargs="+", default=f.default_factory())
        else:
            base = f.type.split("|")[0].strip()  # "str | None" -> "str"
            convert = {"int": int, "float": float, "str": str, "Path": Path}[base]
            parser.add_argument(flag, type=convert, default=f.default)
    return RLConfig(**vars(parser.parse_args(argv)))
