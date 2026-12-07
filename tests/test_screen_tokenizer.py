"""Screen tokenizer behaviour on a tiny random Qwen3-VL (CPU only)."""

import pytest
import torch
from transformers import Qwen3VLConfig, Qwen3VLForConditionalGeneration

from ddcu.screen_tokenizer.delta import DeltaEncoder
from ddcu.screen_tokenizer.distill import DistillConfig, distill_step
from ddcu.screen_tokenizer.integration import compress_inputs, soft_inputs
from ddcu.screen_tokenizer.pruner import KeepPolicy, TokenScorer

IMAGE, START, END = 200, 202, 203
PATCH_DIM = 3 * 2 * 4 * 4  # channels * temporal_patch * patch * patch


@pytest.fixture(scope="module")
def model():
    torch.manual_seed(0)
    config = Qwen3VLConfig(
        text_config=dict(
            hidden_size=64, intermediate_size=128, num_hidden_layers=3, num_attention_heads=4,
            num_key_value_heads=2, head_dim=16, vocab_size=256, max_position_embeddings=512,
            rope_parameters=dict(rope_type="default", rope_theta=10000.0, mrope_section=[4, 2, 2], mrope_interleaved=True),
        ),
        vision_config=dict(
            depth=3, hidden_size=32, intermediate_size=64, num_heads=2, out_hidden_size=64, patch_size=4,
            temporal_patch_size=2, spatial_merge_size=2, num_position_embeddings=64, deepstack_visual_indexes=[0, 1],
        ),
        image_token_id=IMAGE, video_token_id=201, vision_start_token_id=START, vision_end_token_id=END,
    )
    model = Qwen3VLForConditionalGeneration(config).eval()
    model.requires_grad_(False)
    return model


@pytest.fixture
def scorer():
    torch.manual_seed(1)
    return TokenScorer(hidden_size=64, inner_size=32)


def make_inputs(grids: list[tuple[int, int]], seed: int = 0) -> dict:
    """One image per sample, prompt text around it, left-padded like a processor for generation."""
    gen = torch.Generator().manual_seed(seed)
    rows = []
    for h, w in grids:
        n = h * w // 4
        text = torch.randint(1, 150, (7,), generator=gen).tolist()
        rows.append(text[:3] + [START] + [IMAGE] * n + [END] + text[3:])
    length = max(map(len, rows))
    input_ids = torch.tensor([[0] * (length - len(r)) + r for r in rows])
    attention_mask = torch.tensor([[0] * (length - len(r)) + [1] * len(r) for r in rows])
    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "mm_token_type_ids": (input_ids == IMAGE).int(),
        "pixel_values": torch.randn(sum(h * w for h, w in grids), PATCH_DIM, generator=gen),
        "image_grid_thw": torch.tensor([[1, h, w] for h, w in grids]),
    }


@torch.no_grad()
def test_full_keep_matches_unhooked_model(model, scorer):
    inputs = make_inputs([(8, 12)])
    reference = model(**inputs).logits
    compressed = compress_inputs(model, scorer, policy=KeepPolicy(ratio=1.0), **inputs)
    assert compressed.input_ids.shape == inputs["input_ids"].shape
    hooked = model(**compressed.model_kwargs()).logits
    torch.testing.assert_close(hooked, reference, atol=1e-5, rtol=1e-5)

    ref_tokens = model.generate(**inputs, max_new_tokens=6, do_sample=False)
    hooked_tokens = model.generate(**compressed.model_kwargs(), max_new_tokens=6, do_sample=False)
    assert torch.equal(hooked_tokens, ref_tokens)


@pytest.mark.parametrize("merge", [False, True])
@torch.no_grad()
def test_quarter_keep_shrinks_sequence(model, scorer, merge):
    grids = [(8, 12), (4, 8)]  # 24 and 8 visual tokens -> keep 6 and 2
    inputs = make_inputs(grids)
    compressed = compress_inputs(model, scorer, policy=KeepPolicy(ratio=0.25), merge=merge, **inputs)

    assert compressed.kept_tokens == 8 and compressed.total_tokens == 32
    real_lengths = compressed.attention_mask.sum(1).tolist()
    assert real_lengths == [9 + 6, 9 + 2]  # 7 text + start/end + kept visual tokens
    assert (compressed.input_ids == IMAGE).sum(1).tolist() == [6, 2]
    # Text after the image keeps its uncompressed M-RoPE position.
    full_last = model.model.get_rope_index(
        inputs["input_ids"], inputs["mm_token_type_ids"], inputs["image_grid_thw"], attention_mask=inputs["attention_mask"]
    )[0][:, :, -1]
    assert torch.equal(compressed.position_ids[1:, :, -1], full_last)

    out = model(**compressed.model_kwargs())
    assert out.logits.shape[:2] == compressed.input_ids.shape
    generated = model.generate(**compressed.model_kwargs(), max_new_tokens=4, do_sample=False)
    assert generated.shape == (2, compressed.input_ids.shape[1] + 4)


@torch.no_grad()
def test_hardened_soft_mask_matches_dropping(model, scorer):
    """The training path (attention bias log p) at low temperature equals the inference path."""
    torch.nn.init.normal_(scorer.out.weight)
    torch.nn.init.zeros_(scorer.out.bias)
    inputs = make_inputs([(8, 12)])
    compressed = compress_inputs(model, scorer, policy=KeepPolicy(threshold=0.5, min_tokens=0), **inputs)
    assert 0 < compressed.kept_tokens < compressed.total_tokens
    hard = model(**compressed.model_kwargs()).logits[0]

    kwargs, _ = soft_inputs(model, scorer, temperature=1e-3, noise=False, **inputs)
    soft = model(**kwargs).logits[0, compressed.source_index[0]]
    text = compressed.input_ids[0] != IMAGE
    torch.testing.assert_close(soft[text], hard[text], atol=1e-5, rtol=1e-5)


def test_distill_trains_scorer_only(model, scorer):
    inputs = make_inputs([(8, 12)])
    backbone_before = {k: v.clone() for k, v in model.state_dict().items()}
    scorer_before = [p.clone() for p in scorer.parameters()]
    optimizer = torch.optim.SGD(scorer.parameters(), lr=1.0)

    stats = distill_step(model, scorer, optimizer, inputs, DistillConfig(token_weight=0.1, hidden_weight=1.0))

    assert stats["kl"] >= 0 and 0 < stats["kept_fraction"] < 1
    assert all(p.grad is not None for p in scorer.parameters())
    assert scorer.out.weight.grad.abs().sum() > 0
    assert any(not torch.equal(a, b) for a, b in zip(scorer.parameters(), scorer_before))
    assert all(p.grad is None for p in model.parameters())
    assert all(torch.equal(v, backbone_before[k]) for k, v in model.state_dict().items())


@torch.no_grad()
def test_delta_reencodes_only_changed_tokens(model):
    inputs = make_inputs([(8, 12)])
    pixels, grid = inputs["pixel_values"], inputs["image_grid_thw"]
    full = model.model.get_image_features(pixels, grid, return_dict=True).pooler_output[0]

    encoder = DeltaEncoder(model, halo=0)
    first, changed = encoder.encode(pixels, grid)
    assert changed.all() and torch.equal(first.pooler_output[0], full)
    _, changed = encoder.encode(pixels, grid)
    assert not changed.any()

    # Change merged token 5 only (rows 20..23 of the patch layout).
    new_pixels = pixels.clone()
    new_pixels[20:24] += 1.0
    out, changed = encoder.encode(new_pixels, grid)
    assert changed.nonzero().flatten().tolist() == [5]
    new_full = model.model.get_image_features(new_pixels, grid, return_dict=True).pooler_output[0]
    static = torch.arange(24) != 5
    assert torch.equal(out.pooler_output[0][static], full[static])
    assert not torch.allclose(out.pooler_output[0][5], full[5])

    # With a halo covering the whole screen, the subset encode equals a full re-encode.
    wide = DeltaEncoder(model, halo=12)
    wide.encode(pixels, grid)
    out, _ = wide.encode(new_pixels, grid)
    torch.testing.assert_close(out.pooler_output[0][5], new_full[5], atol=1e-5, rtol=1e-5)
