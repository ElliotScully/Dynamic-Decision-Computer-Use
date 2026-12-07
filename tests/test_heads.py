"""Visual-token <-> pixel mapping and the Box pointer head (CPU, real processor)."""

import pytest
import torch
from PIL import Image, ImageDraw

from ddcu.model.backbone import BackboneConfig, load_processor
from ddcu.model.heads import MERGE, BoxHead, TokenGrid, pointer_target

SIZES = [(160, 210), (300, 500), (1280, 720)]


@pytest.fixture(scope="module")
def processor():
    return load_processor(BackboneConfig())


def grid_for(processor, size) -> tuple[TokenGrid, torch.Tensor]:
    out = processor.image_processor(images=[Image.new("RGB", size)], return_tensors="pt")
    return TokenGrid.from_thw(out["image_grid_thw"][0], size), out["image_grid_thw"][0]


@pytest.mark.parametrize("size", SIZES)
def test_token_pixel_round_trip(processor, size):
    grid, thw = grid_for(processor, size)
    assert grid.size == int(thw.prod()) // MERGE**2  # one merged token per 2x2 patches
    for token in range(grid.size):
        offset = (0.25, 0.75)
        found, found_offset = grid.locate(grid.point(token, offset))
        assert found == token
        assert found_offset == pytest.approx(offset, abs=1e-6)
    # The screenshot's far corners land in the first and last tokens.
    assert grid.locate((0, 0))[0] == 0 and grid.locate(size)[0] == grid.size - 1


@pytest.mark.parametrize("size", SIZES[:2])
def test_mapping_matches_processor_patch_order(processor, size):
    """A bright dot drawn at a token's cell center lands in that token's 2x2 patch group."""
    grid, _ = grid_for(processor, size)
    for token in (0, grid.cols + 1, grid.size // 2 + 3, grid.size - 1):
        x, y = grid.point(token)
        image = Image.new("RGB", size, "black")
        ImageDraw.Draw(image).rectangle((x - 2, y - 2, x + 2, y + 2), fill="white")
        pixels = processor.image_processor(images=[image], return_tensors="pt")["pixel_values"]
        bright = (pixels.amax(-1) > 0).nonzero().flatten()  # black normalizes to -1
        assert set((bright // MERGE**2).tolist()) == {token}


def test_pointer_target_is_token_containing_bbox_center():
    grid = TokenGrid(rows=13, cols=10, width=160, height=210)
    all_tokens = torch.arange(grid.size)
    center = (85.0, 112.5)  # bbox (70, 100, 100, 125)
    target, offset = pointer_target(grid, all_tokens, center)
    assert target == 6 * 10 + 5  # row 112.5 / 16.15 = 6, col 85 / 16 = 5
    assert grid.point(target, offset) == pytest.approx(center)

    # Pruned: the target is the position of that token among the kept ones...
    kept = torch.tensor([0, 12, 65, 99])
    assert pointer_target(grid, kept, center)[0] == 2
    # ...or the nearest kept token if it was dropped, with the offset clamped to its cell.
    j, offset = pointer_target(grid, torch.tensor([0, 64, 99]), center)
    assert j == 1 and offset == (1.0, pytest.approx(0.964, abs=0.01))


def test_pointer_scores_only_kept_tokens_and_maps_back_to_pixels():
    torch.manual_seed(0)
    grid = TokenGrid(rows=13, cols=10, width=160, height=210)
    head = BoxHead(hidden_size=32, inner_size=16)
    kept = torch.tensor([3, 17, 42, 88])
    keys = 5 * torch.eye(32)[:4] + 0.01 * torch.randn(4, 32)
    query = keys[2]
    with torch.no_grad():  # identity-like projections: the query matches the key at position 2 (token 42)
        head.query.weight.copy_(torch.eye(16, 32)), head.key.weight.copy_(torch.eye(16, 32))
        head.query.bias.zero_(), head.key.bias.zero_()
    logits, offsets = head(query, keys)
    assert logits.shape == (4,) and offsets.shape == (4, 2)
    x, y = BoxHead.predict(logits, offsets, kept, grid)
    assert int(logits.argmax()) == 2
    assert grid.locate((x, y))[0] == 42  # pixel point lies inside original token 42's cell
