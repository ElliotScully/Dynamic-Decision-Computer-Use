"""Save and load a trained TokenScorer (a small state_dict plus its sizes and run config),
and the trainer state that lets an interrupted S2/SFT run resume from its last checkpoint."""

from __future__ import annotations

import dataclasses
from pathlib import Path

import json

import torch
from peft import load_peft_weights, set_peft_model_state_dict

from ddcu.screen_tokenizer.pruner import TokenScorer


def save_scorer(path: Path, scorer: TokenScorer, step: int, config) -> None:
    """`config` is the run's dataclass config, stored with Paths as strings."""
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": scorer.state_dict(),
            "hidden_size": scorer.visual_proj.in_features,
            "inner_size": scorer.visual_proj.out_features,
            "step": step,
            "config": {k: str(v) if isinstance(v, Path) else v for k, v in dataclasses.asdict(config).items()},
        },
        path,
    )


def load_scorer(path: Path, device: str = "cpu") -> tuple[TokenScorer, dict]:
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    scorer = TokenScorer(checkpoint["hidden_size"], checkpoint["inner_size"]).to(device)
    scorer.load_state_dict(checkpoint["state_dict"])
    return scorer, checkpoint


TRAINER_STATE = "trainer_state.pt"


def save_trainer_state(out_dir: Path, step: int, optimizer, scheduler=None) -> None:
    """<out_dir>/trainer_state.pt: the step plus optimizer (and scheduler) state.

    Written after the step<N> checkpoint, so it always points at a complete one; only the
    latest is kept, and the write goes through a temp file so a crash never leaves it torn.
    """
    state = {"step": step, "optimizer": optimizer.state_dict()}
    if scheduler is not None:
        state["scheduler"] = scheduler.state_dict()
    tmp = out_dir / (TRAINER_STATE + ".tmp")
    torch.save(state, tmp)
    tmp.replace(out_dir / TRAINER_STATE)


def load_trainer_state(out_dir: Path) -> dict | None:
    path = out_dir / TRAINER_STATE
    return torch.load(path, map_location="cpu", weights_only=True) if path.exists() else None


def restore_training(state: dict, model, adapter_dir: Path, optimizer, scheduler=None) -> None:
    """Load the LoRA weights saved in `adapter_dir` into `model` (a PeftModel) and the optimizer/scheduler state."""
    set_peft_model_state_dict(model, load_peft_weights(str(adapter_dir)))
    optimizer.load_state_dict(state["optimizer"])
    if scheduler is not None:
        scheduler.load_state_dict(state["scheduler"])


def trim_metrics(path: Path, step: int) -> None:
    """Drop metrics.jsonl records logged after `step`, so a resumed run does not repeat them."""
    if path.exists():
        lines = [line for line in path.read_text().splitlines() if line.strip() and json.loads(line)["step"] <= step]
        path.write_text("".join(line + "\n" for line in lines))
