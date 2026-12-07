"""Apply token selection to a Qwen3-VL model without patching it.

Integration point: between the vision tower and the LLM. Qwen3-VL (transformers 5.x)
already accepts both pieces we need as forward/generate kwargs:

- `mm_encoder_outputs={"image": ...}`: precomputed merged visual tokens and DeepStack
  features, in the `get_image_features` format. We pass only the kept tokens.
- `position_ids` of shape (4, B, L): a text row plus the 3D M-RoPE rows. We compute the
  full-sequence M-RoPE ids with the model's own `get_rope_index`, then gather the columns
  of the kept tokens, so every kept token keeps its original (t, h, w) position and all
  text after the image keeps the position it had in the uncompressed prompt.

The image placeholder run in `input_ids` is shrunk to the kept count, so the model's own
placeholder mask, `masked_scatter`, and DeepStack injection stay consistent. `generate`
extends the 4-row `position_ids` by +1 per step, which matches the uncompressed model.
"""

from dataclasses import dataclass, field

import torch

from transformers.models.qwen3_vl.modeling_qwen3_vl import BaseModelOutputWithDeepstackFeatures

from .pruner import KeepPolicy, TokenScorer, merge_dropped, relaxed_keep_probs, select_tokens

IMAGE_TYPE = 1  # mm_token_type_ids value for image placeholders


@dataclass
class CompressedInputs:
    """Model kwargs for the compressed sequence, plus bookkeeping for losses and stats."""

    input_ids: torch.Tensor
    attention_mask: torch.Tensor
    position_ids: torch.Tensor
    mm_token_type_ids: torch.Tensor
    mm_encoder_outputs: dict
    source_index: torch.Tensor  # (B, L') index into the original sequence, -1 at padding
    keep_logits: list[torch.Tensor] = field(default_factory=list)
    kept_tokens: int = 0
    total_tokens: int = 0

    def model_kwargs(self) -> dict:
        return {
            "input_ids": self.input_ids,
            "attention_mask": self.attention_mask,
            "position_ids": self.position_ids,
            "mm_token_type_ids": self.mm_token_type_ids,
            "mm_encoder_outputs": self.mm_encoder_outputs,
        }


def image_runs(mm_token_type_ids: torch.Tensor) -> list[list[tuple[int, int]]]:
    """Per sample, the [start, end) spans of image placeholder runs, in sequence order."""
    runs = []
    for row in mm_token_type_ids:
        is_image = torch.cat([row.new_zeros(1), (row == IMAGE_TYPE).int(), row.new_zeros(1)])
        edges = is_image.diff().nonzero().flatten().tolist()
        runs.append(list(zip(edges[0::2], edges[1::2])))
    return runs


def task_embedding(model, input_ids, mm_token_type_ids, attention_mask) -> torch.Tensor:
    """(B, D) mean of the prompt's text-token input embeddings: a cheap task signal."""
    text = (mm_token_type_ids == 0) & attention_mask.bool()
    embeds = model.get_input_embeddings()(input_ids)
    return (embeds * text[..., None]).sum(1) / text.sum(1, keepdim=True).clamp_min(1)


def full_position_ids(model, input_ids, mm_token_type_ids, image_grid_thw, attention_mask) -> torch.Tensor:
    """(4, B, L) position ids for the uncompressed sequence: text row + M-RoPE rows."""
    mrope, _ = model.model.get_rope_index(
        input_ids, mm_token_type_ids, image_grid_thw=image_grid_thw, attention_mask=attention_mask
    )
    return torch.cat([text_positions(attention_mask)[None], mrope], dim=0)


def text_positions(attention_mask: torch.Tensor) -> torch.Tensor:
    return (attention_mask.long().cumsum(-1) - 1).clamp_min(0)


def _score_images(model, scorer, input_ids, attention_mask, mm_token_type_ids, image_grid_thw, pixel_values, image_outputs):
    """Shared front half: encode images (unless given), find their runs, score every token."""
    if attention_mask is None:
        attention_mask = torch.ones_like(input_ids)
    if image_outputs is None:
        image_outputs = model.model.get_image_features(pixel_values, image_grid_thw, return_dict=True)
    runs = image_runs(mm_token_type_ids)
    task = task_embedding(model, input_ids, mm_token_type_ids, attention_mask)
    # Images are numbered in sequence order across the batch, as in `get_rope_index`.
    image_sample = [b for b, sample_runs in enumerate(runs) for _ in sample_runs]
    embeds = image_outputs.pooler_output
    dtype = scorer.out.weight.dtype  # the scorer may run in fp32 on a bf16 backbone
    logits = [scorer(e.to(dtype), task[b].to(dtype)) for e, b in zip(embeds, image_sample)]
    return attention_mask, image_outputs, runs, logits


def compress_inputs(
    model,
    scorer: TokenScorer,
    input_ids: torch.Tensor,
    mm_token_type_ids: torch.Tensor,
    image_grid_thw: torch.Tensor,
    attention_mask: torch.Tensor | None = None,
    pixel_values: torch.Tensor | None = None,
    image_outputs: BaseModelOutputWithDeepstackFeatures | None = None,
    policy: KeepPolicy = KeepPolicy(),
    candidates: list[torch.Tensor] | None = None,
    merge: bool = False,
) -> CompressedInputs:
    """Hard selection: drop unselected visual tokens from the sequence (inference path).

    Pass either `pixel_values` or precomputed `image_outputs` (e.g. from `DeltaEncoder`).
    `candidates[i]` optionally restricts image i's selection (bool per merged token).
    With `merge=True`, dropped tokens are averaged into their most similar kept token.
    The output batch is left-padded.
    """
    attention_mask, image_outputs, runs, logits = _score_images(
        model, scorer, input_ids, attention_mask, mm_token_type_ids, image_grid_thw, pixel_values, image_outputs
    )
    positions = full_position_ids(model, input_ids, mm_token_type_ids, image_grid_thw, attention_mask)

    keep_seq = attention_mask.bool().clone()
    kept_embeds, kept_deepstack = [], [[] for _ in image_outputs.deepstack_features]
    image_idx = 0
    for b, sample_runs in enumerate(runs):
        for start, end in sample_runs:
            cand = None if candidates is None else candidates[image_idx]
            keep = select_tokens(logits[image_idx].detach(), policy, cand)
            tokens = image_outputs.pooler_output[image_idx]
            deepstack = [layer[image_idx] for layer in image_outputs.deepstack_features]
            if merge:
                tokens, *deepstack = merge_dropped(tokens, keep, deepstack)
            else:
                tokens, deepstack = tokens[keep], [d[keep] for d in deepstack]
            kept_embeds.append(tokens)
            for layer, d in zip(kept_deepstack, deepstack):
                layer.append(d)
            keep_seq[b, start:end] = False
            keep_seq[b, start + keep] = True
            image_idx += 1

    source_index = _left_padded_indices(keep_seq)
    gather = source_index.clamp_min(0)
    pad = source_index < 0
    new_mask = (~pad).long()
    mrope = positions[1:].gather(2, gather[None].expand(3, -1, -1)).masked_fill(pad, 0)
    total = sum(r[1] - r[0] for sample_runs in runs for r in sample_runs)
    return CompressedInputs(
        input_ids=input_ids.gather(1, gather).masked_fill(pad, 0),
        attention_mask=new_mask,
        position_ids=torch.cat([text_positions(new_mask)[None], mrope], dim=0),
        mm_token_type_ids=mm_token_type_ids.gather(1, gather).masked_fill(pad, 0),
        mm_encoder_outputs={
            "image": BaseModelOutputWithDeepstackFeatures(
                pooler_output=tuple(kept_embeds),
                deepstack_features=[tuple(layer) for layer in kept_deepstack],
            )
        },
        source_index=source_index,
        keep_logits=logits,
        kept_tokens=sum(e.shape[0] for e in kept_embeds),
        total_tokens=total,
    )


def _left_padded_indices(keep_seq: torch.Tensor) -> torch.Tensor:
    """(B, L') original column of each kept position, left-padded with -1."""
    rows = [row.nonzero().flatten() for row in keep_seq]
    length = max(r.numel() for r in rows)
    out = keep_seq.new_full((len(rows), length), -1, dtype=torch.long)
    for b, r in enumerate(rows):
        out[b, length - r.numel() :] = r
    return out


def soft_inputs(
    model,
    scorer: TokenScorer,
    input_ids: torch.Tensor,
    mm_token_type_ids: torch.Tensor,
    image_grid_thw: torch.Tensor,
    attention_mask: torch.Tensor | None = None,
    pixel_values: torch.Tensor | None = None,
    image_outputs: BaseModelOutputWithDeepstackFeatures | None = None,
    temperature: float = 1.0,
    noise: bool = True,
) -> tuple[dict, torch.Tensor]:
    """Differentiable training path: same sequence, attention to visual token j scaled by p_j.

    Adds log(p_j) to every attention logit whose key is visual token j, so the softmax weight
    on j is multiplied by p_j (p_j -> 0 is equivalent to dropping it). Returns the model kwargs
    (with a 4D float attention mask) and the concatenated keep probabilities of all images.
    """
    attention_mask, image_outputs, runs, logits = _score_images(
        model, scorer, input_ids, attention_mask, mm_token_type_ids, image_grid_thw, pixel_values, image_outputs
    )
    positions = full_position_ids(model, input_ids, mm_token_type_ids, image_grid_thw, attention_mask)
    probs = [relaxed_keep_probs(lg, temperature, noise) for lg in logits]

    dtype = model.dtype
    batch, length = input_ids.shape
    key_bias = torch.zeros(batch, length, dtype=torch.float, device=input_ids.device)
    image_idx = 0
    for b, sample_runs in enumerate(runs):
        for start, end in sample_runs:
            key_bias[b, start:end] = torch.log(probs[image_idx].clamp_min(1e-6))
            image_idx += 1
    min_value = torch.finfo(dtype).min
    causal = torch.ones(length, length, dtype=torch.bool, device=input_ids.device).tril()
    allowed = causal[None] & attention_mask.bool()[:, None, :]
    mask = torch.where(allowed, key_bias[:, None, :], min_value)[:, None].to(dtype)

    kwargs = {
        "input_ids": input_ids,
        "attention_mask": mask,
        "position_ids": positions,
        "mm_token_type_ids": mm_token_type_ids,
        "mm_encoder_outputs": {"image": image_outputs},
    }
    return kwargs, torch.cat(probs)
