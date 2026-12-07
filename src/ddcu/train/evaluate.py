"""Decide-readout agreement between the full-token model and a pruned one.

For each observation, both models read the next-token distribution after
"Answer:" restricted to the choice labels (as `decide.label_readout` does). We
report how often the argmax label matches and KL(full || pruned) over labels.
Random pruning at the same kept fraction is the baseline a learned scorer must beat.
"""

from __future__ import annotations

from pathlib import Path

import torch

from ddcu.screen_tokenizer.integration import compress_inputs
from ddcu.screen_tokenizer.pruner import KeepPolicy, TokenScorer
from ddcu.train.checkpoint import load_scorer
from ddcu.train.data import make_loader, to_device
from ddcu.train.model import load_frozen


class RandomScorer(TokenScorer):
    """Baseline: random keep logits, so top-k keeps a uniformly random subset."""

    def __init__(self, hidden_size: int, seed: int = 0):
        super().__init__(hidden_size, inner_size=1)
        self.generator = torch.Generator().manual_seed(seed)

    def forward(self, visual: torch.Tensor, task: torch.Tensor) -> torch.Tensor:
        return torch.randn(visual.shape[0], generator=self.generator).to(visual.device)


@torch.no_grad()
def compare_batch(model, scorer: TokenScorer, batch: dict, policy: KeepPolicy) -> dict:
    """Summed metrics for one batch (see `evaluate`)."""
    image_outputs = model.model.get_image_features(batch["pixel_values"], batch["image_grid_thw"], return_dict=True)
    full = model(
        input_ids=batch["input_ids"],
        attention_mask=batch["attention_mask"],
        image_grid_thw=batch["image_grid_thw"],
        mm_token_type_ids=batch["mm_token_type_ids"],
        mm_encoder_outputs={"image": image_outputs},
        logits_to_keep=1,
    ).logits[:, -1]
    compressed = compress_inputs(
        model,
        scorer,
        input_ids=batch["input_ids"],
        mm_token_type_ids=batch["mm_token_type_ids"],
        image_grid_thw=batch["image_grid_thw"],
        attention_mask=batch["attention_mask"],
        image_outputs=image_outputs,
        policy=policy,
    )
    pruned = model(**compressed.model_kwargs(), logits_to_keep=1).logits[:, -1]

    agree, kl = 0, 0.0
    for b, ids in enumerate(batch["label_ids"]):
        p = full[b, ids].float().log_softmax(-1)
        q = pruned[b, ids].float().log_softmax(-1)
        agree += int(p.argmax() == q.argmax())
        kl += float((p.exp() * (p - q)).sum())
    keep_prob = torch.cat(compressed.keep_logits).float().sigmoid()
    return {
        "n": len(batch["label_ids"]),
        "images": len(compressed.keep_logits),
        "agree": agree,
        "label_kl": kl,
        "kept_tokens": compressed.kept_tokens,
        "total_tokens": compressed.total_tokens,
        "keep_prob_sum": float(keep_prob.sum()),
    }


def evaluate(model, scorer: TokenScorer, batches, policy: KeepPolicy) -> dict:
    """Mean metrics over `batches` (already on the model's device)."""
    totals: dict[str, float] = {}
    for batch in batches:
        for key, value in compare_batch(model, scorer, batch, policy).items():
            totals[key] = totals.get(key, 0) + value
    return {
        "n": int(totals["n"]),
        "agreement": totals["agree"] / totals["n"],
        "label_kl": totals["label_kl"] / totals["n"],
        "kept_tokens_per_image": totals["kept_tokens"] / totals["images"],
        "total_tokens_per_image": totals["total_tokens"] / totals["images"],
        "kept_fraction": totals["kept_tokens"] / totals["total_tokens"],
        "mean_keep_prob": totals["keep_prob_sum"] / totals["total_tokens"],
    }


def evaluate_checkpoint(
    checkpoint_path: Path,
    data_dir: Path,
    policy: KeepPolicy,
    model_id: str = "Qwen/Qwen3-VL-2B-Instruct",
    device: str = "cuda",
    tiny: bool = False,
    batch_size: int = 4,
    limit: int | None = None,
    seed: int = 0,
) -> dict:
    """Learned scorer vs. random pruning at the same kept fraction, on `data_dir`."""
    model, processor = load_frozen(model_id, device, tiny)
    scorer, checkpoint = load_scorer(checkpoint_path, device)
    loader = make_loader(data_dir, processor, batch_size, shuffle=False, limit=limit)

    def run(s: TokenScorer, p: KeepPolicy) -> dict:
        return evaluate(model, s, (to_device(b, device, model.dtype) for b in loader), p)

    learned = run(scorer, policy)
    random_scorer = RandomScorer(checkpoint["hidden_size"], seed).to(device)
    random = run(random_scorer, KeepPolicy(ratio=learned["kept_fraction"]))
    del random["mean_keep_prob"]  # meaningless for random logits
    return {
        "checkpoint": str(checkpoint_path),
        "step": checkpoint["step"],
        "keep_ratio": policy.ratio,
        "keep_threshold": policy.threshold,
        "learned": learned,
        "random": random,
    }
