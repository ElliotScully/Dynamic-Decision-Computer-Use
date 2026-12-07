"""S2 model: frozen backbone + LoRA on the LLM, the S2 heads, per-task losses and checkpoints.

Each task's forward runs the LLM once (`model.model`, no LM head) and reads hidden
states from the last layer:

- grounding: query = hidden state at position -1 (assistant header), keys = the visual
  tokens' hidden states -> `BoxHead` pointer CE + offset L1.
- parsing: LM head only at answer positions -> next-token CE.
- world model: screen = mean of the visual hidden states, action = hidden state at
  position -1 (after the action text); target = pooled frozen-vision embedding of
  screen k+1 -> `WorldModelHead` MSE of the predicted change.

The vision tower runs once per image under no_grad (it is frozen) and its output is
passed to the LLM as `mm_encoder_outputs`, as in S1.
"""

from __future__ import annotations

import dataclasses
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from peft import LoraConfig, PeftModel, get_peft_model

from ddcu.model.heads import BoxHead, TokenGrid, WorldModelHead, point_in_bbox, pointer_target
from ddcu.screen_tokenizer.integration import CompressedInputs, image_runs
from ddcu.train.model import load_frozen

# LLM projections only; the vision tower's layers are named qkv/proj/linear_fc*.
LORA_TARGETS = r".*language_model.*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)"


class S2Heads(nn.Module):
    def __init__(self, hidden_size: int, vision_size: int, box_inner: int = 256, world_inner: int = 512):
        super().__init__()
        self.sizes = dict(hidden_size=hidden_size, vision_size=vision_size, box_inner=box_inner, world_inner=world_inner)
        self.box = BoxHead(hidden_size, box_inner)
        self.world = WorldModelHead(hidden_size, vision_size, world_inner)


def make_heads(model, box_inner: int = 256, world_inner: int = 512) -> S2Heads:
    config = model.config
    return S2Heads(config.text_config.hidden_size, config.vision_config.out_hidden_size, box_inner, world_inner)


def add_lora(model, rank: int, alpha: int) -> PeftModel:
    config = LoraConfig(r=rank, lora_alpha=alpha, lora_dropout=0.0, target_modules=LORA_TARGETS)
    return get_peft_model(model, config)


def load_s2_model(model_id: str, device: str, tiny: bool, rank: int, alpha: int, grad_checkpointing: bool,
                  max_pixels: int | None = None):
    """(LoRA model, processor). Backbone weights stay frozen; only the adapter trains."""
    model, processor = load_frozen(model_id, device, tiny, max_pixels)
    if grad_checkpointing:
        model.activation_checkpointing_enable({"use_reentrant": False})
    return add_lora(model, rank, alpha), processor


def base_model(model):
    """The Qwen3-VL model under a PeftModel (LoRA layers are injected in place)."""
    return model.get_base_model() if isinstance(model, PeftModel) else model


def encode_images(model, pixel_values, image_grid_thw):
    with torch.no_grad():
        return base_model(model).model.get_image_features(pixel_values, image_grid_thw, return_dict=True)


def last_hidden(model, **kwargs) -> torch.Tensor:
    return base_model(model).model(**kwargs).last_hidden_state


def _llm_inputs(batch: dict, image_outputs) -> dict:
    return {
        "input_ids": batch["input_ids"],
        "attention_mask": batch["attention_mask"],
        "mm_token_type_ids": batch["mm_token_type_ids"],
        "image_grid_thw": batch["image_grid_thw"],
        "mm_encoder_outputs": {"image": image_outputs},
    }


def visual_layout(mm_token_type_ids: torch.Tensor, compressed: CompressedInputs | None = None):
    """Per sample (one image each): positions of its visual tokens in the sequence the LLM
    saw, and their original merged-token indices (all tokens, or the kept ones)."""
    if compressed is None:
        positions = [row.nonzero().flatten() for row in mm_token_type_ids == 1]
        return [(p, torch.arange(p.numel(), device=p.device)) for p in positions]
    starts = [runs[0][0] for runs in image_runs(mm_token_type_ids)]
    out = []
    for b, row in enumerate(compressed.mm_token_type_ids == 1):
        p = row.nonzero().flatten()
        out.append((p, compressed.source_index[b, p] - starts[b]))
    return out


def pointer_outputs(model, heads: S2Heads, batch: dict, compressed: CompressedInputs | None = None):
    """Per sample: (pointer logits, offsets, original token indices, TokenGrid). With
    `compressed` (from `compress_inputs` on this batch), the LLM sees only the kept
    tokens and the pointer chooses among them."""
    if compressed is None:
        image_outputs = encode_images(model, batch["pixel_values"], batch["image_grid_thw"])
        hidden = last_hidden(model, **_llm_inputs(batch, image_outputs))
    else:
        hidden = last_hidden(model, **compressed.model_kwargs())
    out = []
    for b, (positions, token_index) in enumerate(visual_layout(batch["mm_token_type_ids"], compressed)):
        grid = TokenGrid.from_thw(batch["image_grid_thw"][b], batch["image_size"][b])
        logits, offsets = heads.box(hidden[b, -1].float(), hidden[b, positions].float())
        out.append((logits, offsets, token_index, grid))
    return out


def grounding_forward(model, heads: S2Heads, batch: dict, offset_weight: float = 1.0,
                      compressed: CompressedInputs | None = None) -> tuple[torch.Tensor, dict]:
    """Pointer loss and accuracy (see `pointer_outputs`)."""
    layout = pointer_outputs(model, heads, batch, compressed)
    losses, l1s, hits, token_hits = [], [], 0, 0
    for b, (logits, offsets, token_index, grid) in enumerate(layout):
        target, offset = pointer_target(grid, token_index.cpu(), batch["point"][b])
        loss, l1 = BoxHead.loss(logits, offsets, target, offset, offset_weight)
        losses.append(loss)
        l1s.append(l1.item())
        hits += point_in_bbox(BoxHead.predict(logits, offsets, token_index, grid), batch["bbox"][b])
        token_hits += int(logits.argmax()) == target
    loss = torch.stack(losses).mean()
    n = len(layout)
    stats = {"loss": loss.item(), "offset_l1": sum(l1s) / n, "point_acc": hits / n, "token_acc": token_hits / n}
    return loss, stats


def parsing_forward(model, heads: S2Heads, batch: dict) -> tuple[torch.Tensor, dict]:
    """Next-token CE on the answer (element list) tokens; the LM head runs only there."""
    image_outputs = encode_images(model, batch["pixel_values"], batch["image_grid_thw"])
    hidden = last_hidden(model, **_llm_inputs(batch, image_outputs))
    labels = batch["labels"][:, 1:]
    mask = labels != -100
    logits = base_model(model).lm_head(hidden[:, :-1][mask]).float()
    loss = F.cross_entropy(logits, labels[mask])
    accuracy = float((logits.argmax(-1) == labels[mask]).float().mean())
    return loss, {"loss": loss.item(), "token_acc": accuracy, "tokens": int(mask.sum())}


def pooled_vision(image_outputs) -> torch.Tensor:
    """(num_images, V) mean of each image's merged visual tokens from the frozen vision tower."""
    return torch.stack([tokens.float().mean(0) for tokens in image_outputs.pooler_output])


def world_model_forward(model, heads: S2Heads, batch: dict, weight: float = 1.0) -> tuple[torch.Tensor, dict]:
    """MSE of the predicted next-screen embedding, and the copy-current-screen baseline's MSE."""
    current = encode_images(model, batch["pixel_values"], batch["image_grid_thw"])
    target = pooled_vision(encode_images(model, batch["next_pixel_values"], batch["next_image_grid_thw"]))
    hidden = last_hidden(model, **_llm_inputs(batch, current))
    screen = torch.stack([hidden[b, p].float().mean(0) for b, (p, _) in enumerate(visual_layout(batch["mm_token_type_ids"]))])
    current = pooled_vision(current)
    prediction = heads.world(screen, hidden[:, -1].float(), current)
    error, copy_error = heads.world.error(prediction, current, target)
    loss = weight * error.mean()
    return loss, {"loss": loss.item(), "wm_mse": error.mean().item(), "copy_mse": copy_error.mean().item()}


def task_forward(task: str, model, heads: S2Heads, batch: dict, offset_weight: float, wm_weight: float):
    if task in ("grounding", "real_grounding"):
        return grounding_forward(model, heads, batch, offset_weight)
    if task == "parsing":
        return parsing_forward(model, heads, batch)
    return world_model_forward(model, heads, batch, wm_weight)


def save_s2(out_dir: Path, model: PeftModel, heads: S2Heads, step: int, config) -> None:
    """<out_dir>/adapter (PEFT) + <out_dir>/heads.pt (head weights, sizes, step, run config)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out_dir / "adapter")
    torch.save(
        {
            "state_dict": heads.state_dict(),
            "sizes": heads.sizes,
            "step": step,
            "config": {k: str(v) if isinstance(v, Path) else v for k, v in dataclasses.asdict(config).items()},
        },
        out_dir / "heads.pt",
    )


def load_s2(checkpoint_dir: Path, model, device: str = "cpu") -> tuple[PeftModel, S2Heads, dict]:
    """Attach the saved adapter to a frozen backbone and rebuild the heads."""
    checkpoint = torch.load(checkpoint_dir / "heads.pt", map_location=device, weights_only=True)
    heads = S2Heads(**checkpoint["sizes"]).to(device)
    heads.load_state_dict(checkpoint["state_dict"])
    return PeftModel.from_pretrained(model, checkpoint_dir / "adapter"), heads, checkpoint
