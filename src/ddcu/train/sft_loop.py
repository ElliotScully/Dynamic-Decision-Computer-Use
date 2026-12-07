"""Looped-workspace SFT (ECHO pilot, docs/research/opus.md §3): the decide loss read through
`ddcu.model.loop` instead of the plain readout.

Each decide example runs K iterations. With deep supervision the loss is
sum_k w_k · loss_k, with w_k proportional to k (normalised to sum to 1); without it, only the
last iteration counts. loss_k is the label cross-entropy, plus an optional hinge
`max(0, margin - (z_gold - max z_negative))` against the hardest negative choice.
Reason and text examples keep the plain loss (sft.py).
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F

from ddcu.model.loop import Context, LoopWorkspace, run_loop


def iteration_weights(iterations: int, deep: bool) -> list[float]:
    if not deep:
        return [0.0] * (iterations - 1) + [1.0]
    return [k / (iterations * (iterations + 1) / 2) for k in range(1, iterations + 1)]


@dataclass
class LoopObjective:
    workspace: LoopWorkspace
    deep: bool = True
    hinge: float = 0.0  # weight of the margin hinge; 0 turns it off
    margin: float = 1.0

    def example_loss(self, logits: torch.Tensor, target: int) -> torch.Tensor:
        loss = F.cross_entropy(logits, torch.tensor(target, device=logits.device))
        if self.hinge > 0 and len(logits) > 1:
            negatives = logits.clone()
            negatives[target] = float("-inf")
            loss = loss + self.hinge * F.relu(self.margin - (logits[target] - negatives.max()))
        return loss

    def decide_losses(self, model, ctx: Context, batch: dict, iterations: int) -> dict[int, tuple[torch.Tensor, list[bool]]]:
        """Per decide row of the batch: (loss, whether each iteration's argmax is right)."""
        rows = [b for b, kind in enumerate(batch["kind"]) if kind == "decide"]
        if not rows:
            return {}
        r = batch["input_ids"].shape[1] + batch["answer_offset"][rows[0]] - 1  # the token before the label
        history = run_loop(model, self.workspace, ctx, batch["attention_mask"], rows, r,
                           [batch["label_ids"][b] for b in rows], [batch["spans"][b] for b in rows], iterations)
        weights = iteration_weights(len(history), self.deep)
        out = {}
        for j, b in enumerate(rows):
            target = batch["target"][b]
            loss = sum(w * self.example_loss(z[j], target) for w, z in zip(weights, history) if w > 0)
            out[b] = (loss, [int(z[j].argmax()) == target for z in history])
        return out
