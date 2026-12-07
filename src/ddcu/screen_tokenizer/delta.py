"""Temporal delta encoding: re-run the vision tower only on screen regions that changed.

Unit of change: one merged visual token (a 2x2 block of ViT patches, 32x32 px for
Qwen3-VL). The processor lays out `pixel_values` so the rows of merged token j are
`[j*4, j*4+4)`, so a pixel diff at token granularity is a reshape and a max.

What is cached (one screen, i.e. one image per step):
- `pixel_values` the cached tokens were computed from (updated only where re-encoded, so
  sub-threshold changes cannot accumulate unnoticed),
- the merged tokens (`pooler_output`) and every DeepStack level, per merged token.

On a new screenshot with the same grid, the changed tokens plus a `halo` ring of neighbours
for context are re-encoded as one short sequence. Each patch keeps its original rotary
position and interpolated position embedding, passed to the vision tower as precomputed
kwargs. Only the changed tokens' new features are written back; static tokens are reused.
A grid change (resize) or an empty cache triggers a full encode.

The result has the same format as `get_image_features`, so it feeds `compress_inputs`
unchanged. `changed` can also be passed as `candidates` to keep only changed tokens when
the previous screen's tokens are already in the LLM context.
"""

from dataclasses import dataclass

import torch
import torch.nn.functional as F

from transformers.models.qwen3_vl.modeling_qwen3_vl import BaseModelOutputWithDeepstackFeatures
from transformers.vision_utils import get_vision_interpolation_indices_and_weights, get_vision_position_ids


@dataclass
class ScreenCache:
    pixel_values: torch.Tensor  # (patches, patch_dim)
    grid_thw: torch.Tensor  # (1, 3)
    embeds: torch.Tensor  # (tokens, D)
    deepstack: list[torch.Tensor]  # per level, (tokens, D)


def changed_tokens(previous: torch.Tensor, current: torch.Tensor, merge_unit: int, threshold: float) -> torch.Tensor:
    """(tokens,) bool: whether any pixel of the merged token moved by more than `threshold`."""
    diff = (current - previous).abs().reshape(-1, merge_unit * current.shape[-1])
    return diff.amax(-1) > threshold


class DeltaEncoder:
    """Stateful per-episode encoder. Call `reset()` at episode start."""

    def __init__(self, model, threshold: float = 0.0, halo: int = 1):
        self.visual = model.model.visual
        self.merge = self.visual.spatial_merge_size
        self.threshold = threshold
        self.halo = halo
        self.cache: ScreenCache | None = None

    def reset(self) -> None:
        self.cache = None

    @torch.no_grad()
    def encode(self, pixel_values: torch.Tensor, grid_thw: torch.Tensor) -> tuple[BaseModelOutputWithDeepstackFeatures, torch.Tensor]:
        """Encode one screenshot. Returns (features in `get_image_features` format, changed mask)."""
        pixel_values = pixel_values.to(self.visual.dtype)
        cache = self.cache
        if cache is None or not torch.equal(cache.grid_thw, grid_thw):
            out = self.visual(pixel_values, grid_thw=grid_thw)
            self.cache = ScreenCache(pixel_values.clone(), grid_thw.clone(), out.pooler_output, list(out.deepstack_features))
            changed = torch.ones(out.pooler_output.shape[0], dtype=torch.bool, device=pixel_values.device)
            return self._output(), changed

        unit = self.merge**2
        changed = changed_tokens(cache.pixel_values, pixel_values, unit, self.threshold)
        if changed.any():
            context = self._dilate(changed, grid_thw)
            embeds, deepstack = self._encode_subset(pixel_values, grid_thw, context)
            keep = changed[context]  # changed tokens, indexed within the context subset
            cache.embeds[changed] = embeds[keep]
            for cached, fresh in zip(cache.deepstack, deepstack):
                cached[changed] = fresh[keep]
            rows = changed.repeat_interleave(unit)
            cache.pixel_values[rows] = pixel_values[rows]
        return self._output(), changed

    def _dilate(self, changed: torch.Tensor, grid_thw: torch.Tensor) -> torch.Tensor:
        if self.halo == 0:
            return changed
        _, h, w = (grid_thw[0] // torch.tensor([1, self.merge, self.merge])).tolist()
        grid = changed.float().reshape(-1, 1, h, w)  # one map per frame
        size = 2 * self.halo + 1
        return F.max_pool2d(grid, size, stride=1, padding=self.halo).flatten().bool()

    def _encode_subset(self, pixel_values, grid_thw, tokens):
        """Run the vision tower on the patches of `tokens` only, at their original positions."""
        visual = self.visual
        rows = tokens.repeat_interleave(self.merge**2)
        interp_indices, interp_weights = get_vision_interpolation_indices_and_weights(
            grid_thw,
            num_grid_per_side=visual.num_grid_per_side,
            mode=visual.interpolation_mode,
            align_corners=visual.interpolation_align_corners,
            spatial_merge_size=self.merge,
        )
        position_ids = get_vision_position_ids(grid_thw, self.merge)
        n = int(rows.sum())
        out = visual(
            pixel_values[rows],
            grid_thw=grid_thw,
            position_ids=position_ids[rows],
            interp_indices=interp_indices[rows],
            interp_weights=interp_weights[rows],
            cu_seqlens=torch.tensor([0, n], dtype=torch.int32, device=pixel_values.device),
        )
        return out.pooler_output, out.deepstack_features

    def _output(self) -> BaseModelOutputWithDeepstackFeatures:
        cache = self.cache
        return BaseModelOutputWithDeepstackFeatures(
            pooler_output=(cache.embeds.clone(),),
            deepstack_features=[(d.clone(),) for d in cache.deepstack],
        )
