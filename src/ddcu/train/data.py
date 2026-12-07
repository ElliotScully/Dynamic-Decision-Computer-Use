"""Saved MiniWoB observations -> decide-prompt backbone inputs.

S1 distills the exact input the decide head reads: the decide prompt from
`prompts.decide_messages`, pre-filled up to "Answer:". Observations are the
<name>.png + <name>.json pairs written by scripts/dump_samples.py and
scripts/collect_screens.py.
"""

from __future__ import annotations

from functools import partial
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Dataset

from ddcu.env.storage import load_observation
from ddcu.model import prompts
from ddcu.model.backbone import encode_messages
from ddcu.types import Observation



def encode_decide(processor, obs: Observation) -> tuple[dict, list[int]]:
    """Decide-prompt inputs (batch of one) and the label token id of every choice."""
    choices = prompts.build_choices(obs, processor.tokenizer)
    inputs = encode_messages(processor, prompts.decide_messages(obs, choices), continue_final_message=True)
    return inputs, prompts.label_token_ids(processor.tokenizer, choices)


class ScreenDataset(Dataset):
    """Every observation under `root` (sorted by name), encoded on access."""

    def __init__(self, root: Path, processor, limit: int | None = None):
        self.paths = sorted(Path(root).glob("*.json"))[:limit]
        if not self.paths:
            raise FileNotFoundError(f"no observations under {root}")
        self.processor = processor

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, i: int) -> dict:
        inputs, label_ids = encode_decide(self.processor, load_observation(self.paths[i]))
        item = {k: v[0] for k, v in inputs.items() if k in ("input_ids", "attention_mask", "mm_token_type_ids")}
        item.update(
            pixel_values=inputs["pixel_values"],
            image_grid_thw=inputs["image_grid_thw"],
            label_ids=torch.tensor(label_ids),
            name=self.paths[i].stem,
        )
        return item


def collate(items: list[dict], pad_token_id: int) -> dict:
    """Left-pad the sequences (so position -1 is "Answer:" in every row) and stack images.

    `label_ids` and `names` stay per-sample lists; everything else is a model input.
    """
    length = max(item["input_ids"].numel() for item in items)

    def left_pad(key: str, value: int) -> torch.Tensor:
        return torch.stack([
            torch.cat([item[key].new_full((length - item[key].numel(),), value), item[key]]) for item in items
        ])

    return {
        "input_ids": left_pad("input_ids", pad_token_id),
        "attention_mask": left_pad("attention_mask", 0),
        "mm_token_type_ids": left_pad("mm_token_type_ids", 0),
        "pixel_values": torch.cat([item["pixel_values"] for item in items]),
        "image_grid_thw": torch.cat([item["image_grid_thw"] for item in items]),
        "label_ids": [item["label_ids"] for item in items],
        "names": [item["name"] for item in items],
    }


def make_loader(root: Path, processor, batch_size: int, shuffle: bool, limit: int | None = None,
                num_workers: int = 2) -> DataLoader:
    return DataLoader(
        ScreenDataset(root, processor, limit),
        batch_size=batch_size,
        shuffle=shuffle,
        drop_last=shuffle,
        num_workers=num_workers,
        collate_fn=partial(collate, pad_token_id=processor.tokenizer.pad_token_id),
    )


def to_device(batch: dict, device, dtype: torch.dtype) -> dict:
    """Move tensors to `device`; pixel values also take the backbone dtype."""
    moved = {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in batch.items()}
    moved["pixel_values"] = moved["pixel_values"].to(dtype)
    moved["label_ids"] = [ids.to(device) for ids in batch["label_ids"]]
    return moved
