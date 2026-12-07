"""Task-conditioned keep scores for merged visual tokens, plus hard and soft selection.

The scorer sees each visual token after the vision tower's 2x2 merger (LLM hidden size)
and a pooled embedding of the prompt text. It outputs one keep logit per token.

- Inference: `select_tokens` keeps a hard subset (fixed ratio, or adaptive threshold).
- Training: `relaxed_keep_probs` gives a Gumbel-sigmoid keep probability per token, used
  as a soft attention mask (see `integration.soft_inputs`).
"""

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


class TokenScorer(nn.Module):
    """MLP over [visual token, task embedding] producing one keep logit per visual token."""

    def __init__(self, hidden_size: int, inner_size: int = 256, init_keep_logit: float = 4.0):
        super().__init__()
        self.visual_norm = nn.LayerNorm(hidden_size)
        self.task_norm = nn.LayerNorm(hidden_size)
        self.visual_proj = nn.Linear(hidden_size, inner_size)
        self.task_proj = nn.Linear(hidden_size, inner_size)
        self.out = nn.Linear(inner_size, 1)
        # Start close to "keep everything" so the first distillation steps match the teacher.
        nn.init.zeros_(self.out.weight)
        nn.init.constant_(self.out.bias, init_keep_logit)

    def forward(self, visual: torch.Tensor, task: torch.Tensor) -> torch.Tensor:
        """visual: (N, D) tokens of one image; task: (D,) pooled prompt embedding -> (N,) logits."""
        x = self.visual_proj(self.visual_norm(visual)) + self.task_proj(self.task_norm(task))
        return self.out(F.gelu(x)).squeeze(-1)


@dataclass
class KeepPolicy:
    """How many tokens to keep per image at inference.

    With `threshold=None`, keep `round(ratio * N)` tokens. Otherwise keep the tokens whose
    keep probability exceeds `threshold`, clamped to `[min_tokens, max_ratio * N]`.
    """

    ratio: float = 0.25
    threshold: float | None = None
    min_tokens: int = 1
    max_ratio: float = 1.0

    def num_keep(self, logits: torch.Tensor) -> int:
        n = logits.numel()
        if self.threshold is None:
            k = round(self.ratio * n)
        else:
            k = int((torch.sigmoid(logits) > self.threshold).sum())
        return max(min(k, int(self.max_ratio * n), n), min(self.min_tokens, n))


def select_tokens(
    logits: torch.Tensor, policy: KeepPolicy, candidates: torch.Tensor | None = None
) -> torch.Tensor:
    """Indices of the tokens to keep, sorted so raster order (and M-RoPE layout) is preserved.

    `candidates` (bool, (N,)) restricts the selection, e.g. to the regions a delta step changed.
    """
    if candidates is not None:
        logits = logits.masked_fill(~candidates, float("-inf"))
        k = min(policy.num_keep(logits), int(candidates.sum()))
    else:
        k = policy.num_keep(logits)
    return logits.topk(k).indices.sort().values


def relaxed_keep_probs(logits: torch.Tensor, temperature: float = 1.0, noise: bool = True) -> torch.Tensor:
    """Gumbel-sigmoid (binary concrete) keep probabilities; deterministic sigmoid if `noise=False`."""
    if noise:
        u = torch.rand_like(logits).clamp(1e-6, 1 - 1e-6)
        logits = logits + torch.log(u) - torch.log1p(-u)
    return torch.sigmoid(logits / temperature)


def merge_dropped(tokens: torch.Tensor, keep: torch.Tensor, extra: list[torch.Tensor] = ()) -> list[torch.Tensor]:
    """ToMe-style: average each dropped token into its most similar kept token.

    Returns the merged kept tokens followed by `extra` tensors (e.g. DeepStack features) merged
    with the same assignment, so all stay row-aligned.
    """
    dropped = torch.ones(tokens.shape[0], dtype=torch.bool, device=tokens.device)
    dropped[keep] = False
    if not dropped.any():
        return [tokens[keep]] + [e[keep] for e in extra]
    sim = F.normalize(tokens[dropped], dim=-1) @ F.normalize(tokens[keep], dim=-1).T
    target = sim.argmax(-1)
    counts = torch.ones(keep.numel(), device=tokens.device).index_add(
        0, target, torch.ones_like(target, dtype=torch.float)
    )
    merged = []
    for t in [tokens, *extra]:
        summed = t[keep].float().index_add(0, target, t[dropped].float())
        merged.append((summed / counts[:, None]).to(t.dtype))
    return merged
