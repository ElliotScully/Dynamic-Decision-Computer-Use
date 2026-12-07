"""Heads on top of the LLM hidden states: the Box pointer and the latent world model.

Visual-token geometry (Qwen3-VL): the processor resizes the whole screenshot to
(16*h, 16*w) pixels, with h and w from `image_grid_thw` = (t, h, w), cuts 16 px
patches and the vision merger fuses each 2x2 block of patches into one token. Merged
token i covers row i // cols, column i % cols of a (h/2, w/2) grid, in raster order.
Since the resize stretches the full image (no crop or pad), a token covers a
(width / cols) x (height / rows) cell of the original screenshot, and the mapping
needs only the grid and the original size (`TokenGrid`).

With the screen tokenizer's pruning, the LLM sees only the kept tokens. Heads take
each visual hidden state together with its original token index, so pointing and
pixel mapping work on any kept subset.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from ddcu.types import BBox, Point

MERGE = 2  # Qwen3-VL spatial merge size: 2x2 patches -> one LLM visual token


@dataclass(frozen=True)
class TokenGrid:
    """Merged visual-token grid of one image, in original screenshot pixels."""

    rows: int
    cols: int
    width: float  # original screenshot size
    height: float

    @classmethod
    def from_thw(cls, grid_thw, image_size: tuple[float, float]) -> TokenGrid:
        """`grid_thw`: one row of the processor's `image_grid_thw`; `image_size`: (width, height)."""
        _, h, w = (int(v) for v in grid_thw)
        return cls(rows=h // MERGE, cols=w // MERGE, width=image_size[0], height=image_size[1])

    @property
    def size(self) -> int:
        return self.rows * self.cols

    def locate(self, point: Point) -> tuple[int, tuple[float, float]]:
        """Token containing `point`, and the point's offset inside that token's cell, in [0, 1]."""
        gx = min(max(point[0] / self.width * self.cols, 0.0), self.cols - 1e-6)
        gy = min(max(point[1] / self.height * self.rows, 0.0), self.rows - 1e-6)
        col, row = int(gx), int(gy)
        return row * self.cols + col, (gx - col, gy - row)

    def point(self, token: int, offset: tuple[float, float] = (0.5, 0.5)) -> Point:
        """Screenshot pixel at `offset` inside token `token`'s cell (the cell center by default)."""
        row, col = divmod(int(token), self.cols)
        return ((col + offset[0]) * self.width / self.cols, (row + offset[1]) * self.height / self.rows)


def bbox_center(bbox: BBox) -> Point:
    x0, y0, x1, y1 = bbox
    return (x0 + x1) / 2, (y0 + y1) / 2


def point_in_bbox(point: Point, bbox: BBox) -> bool:
    x0, y0, x1, y1 = bbox
    return x0 <= point[0] <= x1 and y0 <= point[1] <= y1


def pointer_target(grid: TokenGrid, token_index: torch.Tensor, point: Point) -> tuple[int, tuple[float, float]]:
    """Target for a pointer over the visual tokens `token_index` (original indices, kept subset).

    Returns the position in `token_index` of the token containing `point` and the
    in-cell offset. If that token was pruned, the nearest kept token (cell centers)
    is the target and the offset is clamped to its cell.
    """
    token, offset = grid.locate(point)
    hits = (token_index == token).nonzero().flatten()
    if hits.numel():
        return int(hits[0]), offset
    centers = torch.tensor([grid.point(int(t)) for t in token_index])
    j = int(((centers - torch.tensor(point)) ** 2).sum(-1).argmin())
    row, col = divmod(int(token_index[j]), grid.cols)
    fx = point[0] / grid.width * grid.cols - col
    fy = point[1] / grid.height * grid.rows - row
    return j, (min(max(fx, 0.0), 1.0), min(max(fy, 0.0), 1.0))


class BoxHead(nn.Module):
    """Pointer over visual tokens plus an in-cell offset (SPEC §3.3 Box).

    Scores each visual token's hidden state against the hidden state at a query
    position (scaled dot product of projections), and regresses the (x, y) offset
    inside a token's cell from [query, token].
    """

    def __init__(self, hidden_size: int, inner_size: int = 256):
        super().__init__()
        self.query_norm = nn.LayerNorm(hidden_size)
        self.key_norm = nn.LayerNorm(hidden_size)
        self.query = nn.Linear(hidden_size, inner_size)
        self.key = nn.Linear(hidden_size, inner_size)
        self.offset = nn.Sequential(nn.Linear(2 * inner_size, inner_size), nn.GELU(), nn.Linear(inner_size, 2))

    def forward(self, query: torch.Tensor, keys: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """query: (D,) hidden state; keys: (N, D) visual hidden states -> logits (N,), offsets (N, 2) in [0, 1]."""
        q = self.query(self.query_norm(query))
        k = self.key(self.key_norm(keys))
        logits = k @ q / math.sqrt(q.shape[-1])
        offsets = torch.sigmoid(self.offset(torch.cat([q.expand_as(k), k], dim=-1)))
        return logits, offsets

    @staticmethod
    def loss(logits, offsets, target: int, target_offset, offset_weight: float = 1.0) -> tuple[torch.Tensor, torch.Tensor]:
        """(pointer CE, L1 of the target token's offset); the total is CE + offset_weight * L1."""
        ce = F.cross_entropy(logits[None], torch.tensor([target], device=logits.device))
        l1 = (offsets[target] - torch.tensor(target_offset, device=offsets.device, dtype=offsets.dtype)).abs().mean()
        return ce + offset_weight * l1, l1

    @staticmethod
    def predict(logits, offsets, token_index: torch.Tensor, grid: TokenGrid) -> Point:
        """Pixel point: the best-scoring kept token, shifted by its predicted offset."""
        j = int(logits.argmax())
        return grid.point(int(token_index[j]), tuple(offsets[j].tolist()))


def standardize(x: torch.Tensor) -> torch.Tensor:
    """Per-vector zero mean, unit variance over features (layer norm without affine)."""
    return F.layer_norm(x.float(), x.shape[-1:])


class WorldModelHead(nn.Module):
    """Latent world model (SPEC §3.6): predict how screen k's pooled vision embedding changes.

    Inputs: the pooled LLM hidden states of screen k, an action embedding (LLM hidden
    state after the action text) and screen k's pooled vision embedding. Output: the
    change std(next) - std(current) of the standardized embeddings, in units of the
    typical change size, so targets are O(1) even though consecutive screens are
    nearly identical. That size (`delta_ms`, mean square of the change per feature) is
    an EMA over training batches, saved with the head. The last layer starts at zero,
    so an untrained head is the copy-current-screen baseline.
    """

    def __init__(self, hidden_size: int, vision_size: int, inner_size: int = 512, momentum: float = 0.99):
        super().__init__()
        self.momentum = momentum
        self.screen_norm = nn.LayerNorm(hidden_size)
        self.action_norm = nn.LayerNorm(hidden_size)
        self.net = nn.Sequential(
            nn.Linear(2 * hidden_size + vision_size, inner_size), nn.GELU(), nn.Linear(inner_size, vision_size)
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)
        self.register_buffer("delta_ms", torch.zeros(()))

    def forward(self, screen: torch.Tensor, action: torch.Tensor, current: torch.Tensor) -> torch.Tensor:
        """(B, D), (B, D), (B, V) pooled vision embedding of screen k -> (B, V) predicted scaled change."""
        x = torch.cat([self.screen_norm(screen), self.action_norm(action), standardize(current)], dim=-1)
        return self.net(x)

    def error(self, prediction: torch.Tensor, current: torch.Tensor, next_vision: torch.Tensor):
        """Per-sample MSE of the predicted change, and of the copy baseline (predicting no change).

        Both are (B,) in units of the typical change, so the copy baseline averages ~1.
        The model's error is the training loss (mean) and, per sample, the gate's
        uncertainty feature. Training mode updates `delta_ms`.
        """
        delta = standardize(next_vision) - standardize(current)
        batch_ms = delta.pow(2).mean().detach()
        if self.delta_ms == 0:  # first batch seen: start the scale there
            self.delta_ms.copy_(batch_ms)
        elif self.training:
            self.delta_ms.mul_(self.momentum).add_((1 - self.momentum) * batch_ms)
        target = delta / self.delta_ms.clamp_min(1e-12).sqrt()
        return (prediction - target).pow(2).mean(-1), target.pow(2).mean(-1)
