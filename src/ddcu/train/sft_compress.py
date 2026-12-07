"""Compression-aware SFT: run a batch through the frozen S1 screen tokenizer.

The trained TokenScorer is a fixed input transform here: `compress_inputs` drops the
unselected visual tokens (no gradient reaches the scorer), and the loss targets move
from original to compressed positions via `source_index`. Targets sit only on text
tokens, which compression never drops, so the remap is exact.
"""

from __future__ import annotations

import torch

from ddcu.screen_tokenizer.integration import compress_inputs
from ddcu.screen_tokenizer.pruner import KeepPolicy, TokenScorer
from ddcu.train.sft_data import IGNORE


def remap_labels(labels: torch.Tensor, source_index: torch.Tensor) -> torch.Tensor:
    """(B, L') labels at the compressed positions; IGNORE at padding."""
    remapped = labels.gather(1, source_index.clamp_min(0)).masked_fill(source_index < 0, IGNORE)
    assert torch.equal((remapped != IGNORE).sum(1), (labels != IGNORE).sum(1)), "compression dropped a target"
    return remapped


@torch.no_grad()
def compress_batch(model, scorer: TokenScorer, keep_ratio: float, batch: dict) -> dict:
    """The same SFT batch with pruned screens. `model` is the base (non-PEFT) VLM.

    Visual tokens come in as `mm_encoder_outputs` plus explicit `position_ids`, so the
    model call skips the vision tower; `pixel_values` and `image_grid_thw` are dropped.
    Per-sample fields (`answer_offset`, `label_ids`, `target`, `kind`) are unchanged:
    answers are counted from the end, and the tail of every sequence is text.
    """
    compressed = compress_inputs(
        model, scorer,
        input_ids=batch["input_ids"],
        mm_token_type_ids=batch["mm_token_type_ids"],
        image_grid_thw=batch["image_grid_thw"],
        attention_mask=batch["attention_mask"],
        pixel_values=batch["pixel_values"],
        policy=KeepPolicy(ratio=keep_ratio),
    )
    rest = {k: v for k, v in batch.items() if k not in ("pixel_values", "image_grid_thw")}
    return {**rest, **compressed.model_kwargs(), "labels": remap_labels(batch["labels"], compressed.source_index)}
