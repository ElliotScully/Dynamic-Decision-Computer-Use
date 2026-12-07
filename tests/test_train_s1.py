"""S1 training pipeline on a tiny random Qwen3-VL with the real processor (CPU only)."""

import dataclasses
import json

import pytest
import torch

from ddcu.model.backbone import BackboneConfig, load_processor
from ddcu.model.synthetic import synthetic_observation
from ddcu.screen_tokenizer.distill import DistillConfig, distill_forward
from ddcu.screen_tokenizer.integration import compress_inputs
from ddcu.screen_tokenizer.pruner import KeepPolicy, TokenScorer
from ddcu.train.data import ScreenDataset, collate
from ddcu.train.evaluate import evaluate
from ddcu.train.model import tiny_qwen3vl
from ddcu.train.checkpoint import load_scorer, save_scorer
from ddcu.train.s1 import S1Config, sample_targets


@pytest.fixture(scope="module")
def model():
    return tiny_qwen3vl().requires_grad_(False).eval()


@pytest.fixture(scope="module")
def batch(tmp_path_factory):
    """Two saved observations of different prompt lengths, loaded and collated."""
    root = tmp_path_factory.mktemp("screens")
    observations = [
        synthetic_observation("Click the Submit button."),
        synthetic_observation('Enter "Alice" in the text box, then press Submit.', text_options=["Alice", "Bob"]),
    ]
    for i, obs in enumerate(observations):
        obs.screenshot.save(root / f"obs_{i}_0.png")
        record = {"task": obs.task, "step": 0, "candidates": [dataclasses.asdict(c) for c in obs.candidates],
                  "text_options": obs.text_options}
        (root / f"obs_{i}_0.json").write_text(json.dumps(record))
    processor = load_processor(BackboneConfig())
    dataset = ScreenDataset(root, processor)
    return collate([dataset[0], dataset[1]], pad_token_id=processor.tokenizer.pad_token_id)


def test_collated_batch_runs_through_hooked_model(model, batch):
    lengths = batch["attention_mask"].sum(1)
    assert lengths[0] != lengths[1] and batch["attention_mask"][:, -1].all()  # left-padded
    assert len(batch["label_ids"]) == 2 and batch["image_grid_thw"].shape == (2, 3)

    scorer = TokenScorer(model.config.text_config.hidden_size, inner_size=16)
    compressed = compress_inputs(
        model, scorer, input_ids=batch["input_ids"], mm_token_type_ids=batch["mm_token_type_ids"],
        image_grid_thw=batch["image_grid_thw"], attention_mask=batch["attention_mask"],
        pixel_values=batch["pixel_values"], policy=KeepPolicy(ratio=0.33),
    )
    assert compressed.kept_tokens == pytest.approx(0.33 * compressed.total_tokens, abs=2)
    with torch.no_grad():
        assert torch.isfinite(model(**compressed.model_kwargs()).logits).all()

    # Keeping everything reproduces the full model's decide readout exactly.
    full = evaluate(model, scorer, [batch], KeepPolicy(ratio=1.0))
    assert full["agreement"] == 1.0 and full["label_kl"] == pytest.approx(0.0, abs=1e-6)


def test_training_steps_decrease_loss_on_fixed_batch(model, batch):
    torch.manual_seed(0)
    scorer = TokenScorer(model.config.text_config.hidden_size, inner_size=16)
    optimizer = torch.optim.AdamW(scorer.parameters(), lr=0.05)
    config = DistillConfig(token_weight=0.1, temperature=0.5, noise=False)
    targets = sample_targets(batch, max_targets=8, generator=torch.Generator().manual_seed(0))
    assert targets.sum(1).tolist() == [8, 8] and targets[:, -1].all()

    losses = []
    for _ in range(6):
        loss, stats = distill_forward(model, scorer, batch, config, targets)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        losses.append(stats["loss"])
    assert losses[-1] < losses[0]
    assert all(p.grad is None for p in model.parameters())


def test_scorer_checkpoint_round_trips(tmp_path):
    scorer = TokenScorer(64, inner_size=16)
    torch.nn.init.normal_(scorer.out.weight)
    path = tmp_path / "scorer.pt"
    save_scorer(path, scorer, step=7, config=S1Config())

    loaded, checkpoint = load_scorer(path)
    assert checkpoint["step"] == 7 and checkpoint["config"]["data_dir"] == "data/screens"
    visual, task = torch.randn(10, 64), torch.randn(64)
    torch.testing.assert_close(loaded(visual, task), scorer(visual, task))
