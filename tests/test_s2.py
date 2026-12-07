"""S2 data, losses, pruning-aware grounding and checkpoints on a tiny random Qwen3-VL (CPU only)."""

import dataclasses
import json
import shutil

import pytest
import torch

from ddcu.env.miniwob_env import describe_action
from ddcu.env.storage import load_action, save_observation
from ddcu.model.backbone import BackboneConfig, load_processor
from ddcu.model.synthetic import synthetic_observation
from ddcu.screen_tokenizer.integration import compress_inputs
from ddcu.screen_tokenizer.pruner import KeepPolicy, TokenScorer, select_tokens
from ddcu.train.model import tiny_qwen3vl
from ddcu.train.s2 import S2Config, train
from ddcu.train.s2_data import (
    GroundingDataset, ParsingDataset, WorldModelDataset, collate, consecutive_pairs, observation_paths,
    referring_phrases,
)
from ddcu.train.s2_model import (
    add_lora, encode_images, grounding_forward, load_s2, make_heads, save_s2, task_forward, visual_layout,
)
from ddcu.types import Action, ActionType


@pytest.fixture(scope="module")
def processor():
    return load_processor(BackboneConfig())


@pytest.fixture(scope="module")
def screens(tmp_path_factory):
    """One two-step episode (click Submit, then a changed screen) plus a single screen."""
    root = tmp_path_factory.mktemp("screens")
    first = synthetic_observation("Click the Submit button.")
    action = Action(ActionType.CLICK, candidate=2)
    second = dataclasses.replace(synthetic_observation("Now click Help."), step=1,
                                 history=[describe_action(action, first.candidates)])
    other = synthetic_observation('Enter "Alice" in the text box.', text_options=["Alice"])
    save_observation(first, root / "synth_0_0", action)
    save_observation(second, root / "synth_0_1", Action(ActionType.DONE))
    save_observation(other, root / "synth_1_0")
    return root


def tiny_lora():
    return add_lora(tiny_qwen3vl(), rank=4, alpha=8)


def batches(screens, processor) -> dict:
    paths = observation_paths(screens)
    pad = processor.tokenizer.pad_token_id
    grounding = GroundingDataset(paths, processor, train=False)
    return {
        "grounding": collate([grounding[i] for i in range(4)], pad),
        "parsing": collate([ParsingDataset(paths, processor, 512)[i] for i in range(2)], pad),
        "world_model": collate([WorldModelDataset(paths, processor)[0]], pad),
    }


def test_examples_from_saved_screens(screens, processor):
    first = synthetic_observation()
    phrases = referring_phrases(first.candidates, *first.screenshot.size)
    assert phrases[2] == ['the button "Submit"', '"Submit"']
    assert phrases[0] == ['the text field next to "Submit"']  # no text: named by the nearest text element

    paths = observation_paths(screens)
    assert load_action(screens / "synth_0_0.json") == Action(ActionType.CLICK, candidate=2)
    assert load_action(screens / "synth_1_0.json") is None
    assert consecutive_pairs(paths) == [(screens / "synth_0_0.json", screens / "synth_0_1.json")]
    pair = WorldModelDataset(paths, processor)[0]
    assert pair["action"] == 'click [2] button "Submit" @(118,112)' and pair["next_image_grid_thw"].shape == (1, 3)
    saved = (screens / "synth_0_0.json").read_text()
    (screens / "synth_0_0.json").write_text(json.dumps({**json.loads(saved), "action": None}))
    assert WorldModelDataset(paths, processor)[0]["action"] == 'click button "Submit"'  # older data: history line
    (screens / "synth_0_0.json").write_text(saved)

    batch = batches(screens, processor)["parsing"]
    answer = processor.tokenizer.decode(batch["labels"][0][batch["labels"][0] != -100])
    assert answer.startswith('[0] input_text "" @(80,75)') and answer.endswith("<|im_end|>")


def test_pruned_grounding_points_only_at_kept_tokens(screens, processor):
    model = tiny_lora().eval()
    heads = make_heads(model)
    batch = batches(screens, processor)["grounding"]
    scorer = TokenScorer(model.config.text_config.hidden_size, inner_size=16)
    torch.nn.init.normal_(scorer.out.weight)  # distinct keep logits per token

    def compress(ratio):
        return compress_inputs(
            model.get_base_model(), scorer, input_ids=batch["input_ids"], mm_token_type_ids=batch["mm_token_type_ids"],
            image_grid_thw=batch["image_grid_thw"], attention_mask=batch["attention_mask"],
            image_outputs=encode_images(model, batch["pixel_values"], batch["image_grid_thw"]),
            policy=KeepPolicy(ratio=ratio),
        )

    with torch.no_grad():
        compressed = compress(0.33)
        layout = visual_layout(batch["mm_token_type_ids"], compressed)
        for (positions, token_index), logits in zip(layout, compressed.keep_logits):
            # The pointer's candidates are exactly the kept tokens, under their original indices.
            assert token_index.tolist() == select_tokens(logits, KeepPolicy(ratio=0.33)).tolist()
            assert positions.numel() == 43
        _, pruned = grounding_forward(model, heads, batch, compressed=compressed)

        # Keeping every token reproduces the unpruned pointer exactly.
        _, full = grounding_forward(model, heads, batch)
        _, kept_all = grounding_forward(model, heads, batch, compressed=compress(1.0))
    assert kept_all == pytest.approx(full, abs=1e-4)
    assert 0 <= pruned["point_acc"] <= 1


def test_training_steps_decrease_combined_loss(screens, processor):
    torch.manual_seed(0)
    model = tiny_lora().train()
    heads = make_heads(model)
    params = [p for p in model.parameters() if p.requires_grad] + list(heads.parameters())
    optimizer = torch.optim.AdamW(params, lr=3e-3)
    fixed = batches(screens, processor)

    losses = []
    for _ in range(8):
        optimizer.zero_grad()
        total = 0.0
        for task, batch in fixed.items():
            loss, _ = task_forward(task, model, heads, batch, offset_weight=1.0, wm_weight=1.0)
            loss.backward()
            total += loss.item()
        optimizer.step()
        losses.append(total)
    assert losses[-1] < 0.9 * losses[0]
    trained = {n for n, p in model.named_parameters() if p.grad is not None}
    assert trained and all("lora_" in n and "language_model" in n for n in trained)


def test_checkpoint_round_trip(screens, processor, tmp_path):
    torch.manual_seed(0)
    model = tiny_lora().eval()
    heads = make_heads(model)
    for p in [*model.parameters(), *heads.parameters()]:
        if p.requires_grad:
            torch.nn.init.normal_(p, std=0.02)  # LoRA B starts at zero; make the adapter matter
    batch = batches(screens, processor)["grounding"]
    with torch.no_grad():
        _, before = grounding_forward(model, heads, batch)
    save_s2(tmp_path / "ckpt", model, heads, step=3, config=S2Config())

    loaded, loaded_heads, checkpoint = load_s2(tmp_path / "ckpt", tiny_qwen3vl())
    assert checkpoint["step"] == 3 and checkpoint["config"]["out_dir"] == "checkpoints/s2/run"
    with torch.no_grad():
        _, after = grounding_forward(loaded.eval(), loaded_heads, batch)
    assert after == pytest.approx(before, abs=1e-5)


def test_training_resumes_from_the_last_checkpoint(screens, tmp_path):
    for split in ("train", "val"):
        shutil.copytree(screens, tmp_path / "data" / split)
    config = S2Config(tiny=True, device="cpu", data_dir=tmp_path / "data", out_dir=tmp_path / "run", steps=2,
                      batch_size=1, grad_accum=1, eval_every=2, log_every=1, num_workers=0, val_limit=None)
    saves = []
    train(config, on_save=lambda: saves.append(1))
    with open(config.out_dir / "metrics.jsonl", "a") as f:  # logged after step 2, then preempted
        f.write(json.dumps({"step": 3, "split": "train"}) + "\n")

    train(dataclasses.replace(config, steps=4), on_save=lambda: saves.append(1))
    records = [json.loads(line) for line in (config.out_dir / "metrics.jsonl").read_text().splitlines()]
    assert [r["step"] for r in records if r["split"] == "train"] == [1, 2, 3, 4]
    assert [r["step"] for r in records if r["split"] == "val"] == [0, 2, 4]
    state = torch.load(config.out_dir / "trainer_state.pt", weights_only=True)
    assert state["step"] == 4 and len(saves) == 3
    # Adam moments carried over (a param only steps when its task was drawn)
    assert max(int(s["step"]) for s in state["optimizer"]["state"].values()) == 4
