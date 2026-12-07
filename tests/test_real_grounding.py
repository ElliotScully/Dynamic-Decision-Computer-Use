"""Real-screen grounding: OS-Atlas conversion to manifests and mixing them into S2 (CPU, tiny backbone)."""

import dataclasses
import io
import json
import random
import zipfile

import pytest
import torch
from PIL import Image

from ddcu.data.grounding import GROUNDING_PROMPTS, parse_point, read_manifest, write_manifest
from ddcu.data.osatlas import convert_screen, iter_json_array
from ddcu.env.storage import save_observation
from ddcu.model.backbone import PIXELS_PER_VISUAL_TOKEN, BackboneConfig, load_processor
from ddcu.model.heads import TokenGrid, point_in_bbox
from ddcu.model.synthetic import synthetic_observation
from ddcu.train.s2 import S2Config, train
from ddcu.train.s2_data import ManifestGroundingDataset

SCREEN = {  # one OS-Atlas desktop record: bbox in [0, 1] (x0, y0, x1, y1)
    "img_filename": "shot.png",
    "elements": [
        {"instruction": "Save to Google Drive", "bbox": [0.51, 0.29, 0.56, 0.36], "data_type": "link"},
        {"instruction": "  More   options ", "bbox": [0.91, 0.09, 0.93, 0.12], "data_type": "push-button"},
        {"instruction": "Café ☕", "bbox": [0.0, 0.0, 0.05, 0.02], "data_type": "menu"},
        {"instruction": "Home", "bbox": [0.1, 0.1, 0.2, 0.15]},  # "Home" twice: ambiguous
        {"instruction": "Home", "bbox": [0.3, 0.1, 0.4, 0.15]},
        {"instruction": "Off screen", "bbox": [0.9, 0.5, 1.09, 0.6]},
        {"instruction": "Whole page", "bbox": [0.0, 0.0, 1.0, 1.0]},
        {"instruction": "\U001001c9", "bbox": [0.6, 0.6, 0.7, 0.7]},  # icon-font glyph, no letters
        {"instruction": "0", "bbox": [0.6, 0.8, 0.7, 0.9]},
        {"instruction": "Tiny", "bbox": [0.5, 0.5, 0.5005, 0.5005]},
    ],
}
KEPT = {"Save to Google Drive", "More options", "Café ☕"}


@pytest.fixture(scope="module")
def processor():
    return load_processor(BackboneConfig(max_pixels=256 * PIXELS_PER_VISUAL_TOKEN))


@pytest.fixture(scope="module")
def real_dir(tmp_path_factory):
    """OS-Atlas record + 2560x1440 screenshot in a zip -> train/val manifests of the converted rows."""
    root = tmp_path_factory.mktemp("real")
    buffer = io.BytesIO()
    Image.new("RGB", (2560, 1440), "white").save(buffer, "PNG")
    archive_path = root / "shots.zip"
    with zipfile.ZipFile(archive_path, "w") as archive:
        archive.writestr("shot.png", buffer.getvalue())
    with zipfile.ZipFile(archive_path) as archive:
        rows = convert_screen(archive, SCREEN, "linux", root, max_pixels=1024 * 1024, per_screen=5,
                              rng=random.Random(0))
    write_manifest(rows, root / "train.jsonl")
    write_manifest(rows[:2], root / "val.jsonl")
    return root


def test_json_array_streams_across_chunks():
    data = json.dumps([SCREEN, {"img_filename": "b.png", "elements": []}], indent=2).encode()
    assert list(iter_json_array(io.BytesIO(data), chunk_size=7)) == [SCREEN, {"img_filename": "b.png", "elements": []}]


def test_converted_examples_point_inside_bbox_at_a_valid_token(real_dir, processor):
    rows = read_manifest(real_dir / "train.jsonl")
    assert {r["phrase"] for r in rows} == KEPT
    assert all(r["platform"] == "desktop" and r["source"] == "osatlas/linux" for r in rows)
    image = Image.open(rows[0]["image"])
    assert image.size[0] * image.size[1] <= 1024 * 1024 and image.size[0] / image.size[1] == pytest.approx(16 / 9, rel=1e-2)
    save = next(r for r in rows if r["phrase"] == "Save to Google Drive")
    assert save["bbox"] == pytest.approx([0.51 * image.size[0], 0.29 * image.size[1], 0.56 * image.size[0],
                                          0.36 * image.size[1]], abs=0.01)

    dataset = ManifestGroundingDataset(real_dir / "train.jsonl", processor)
    for i in range(len(dataset)):
        item = dataset[i]
        assert item["phrase"] == f'"{dataset.rows[i]["phrase"]}"'
        assert point_in_bbox(item["point"], item["bbox"])
        grid = TokenGrid.from_thw(item["image_grid_thw"][0], item["image_size"])
        assert grid.size <= 256 and int((item["mm_token_type_ids"] == 1).sum()) == grid.size
        token, offset = grid.locate(item["point"])
        assert 0 <= token < grid.size and all(0 <= v <= 1 for v in offset)
        assert point_in_bbox(grid.point(token, offset), item["bbox"])


def test_s2_mixes_real_grounding_with_miniwob(real_dir, tmp_path):
    for split in ("train", "val"):
        (tmp_path / "screens" / split).mkdir(parents=True)
        first = synthetic_observation("Click the Submit button.")  # a two-step episode: one world-model pair
        save_observation(first, tmp_path / "screens" / split / "synth_0_0")
        save_observation(dataclasses.replace(first, step=1, history=["click"]), tmp_path / "screens" / split / "synth_0_1")
    config = S2Config(
        tiny=True, device="cpu", data_dir=tmp_path / "screens", out_dir=tmp_path / "out", steps=3, batch_size=2,
        grad_accum=2, mix_grounding=0.5, mix_parsing=0.0, mix_world_model=0.0, real_dir=real_dir,
        mix_real_grounding=0.5, max_visual_tokens=256, eval_every=3, log_every=3, num_workers=0,
    )
    torch.manual_seed(0)
    train(config)
    records = [json.loads(line) for line in (tmp_path / "out" / "metrics.jsonl").read_text().splitlines()]
    trained = next(r for r in records if r["split"] == "train")
    assert "grounding/loss" in trained and "real_grounding/loss" in trained
    val = records[-1]
    assert val["split"] == "val" and val["grounding/n"] == 8 and val["real_grounding/n"] == 2
    assert (tmp_path / "out" / "last" / "heads.pt").exists()


def test_parse_point_reads_qwen_json_uitars_tuples_and_boxes():
    size = (2000, 1000)
    assert parse_point('{"point_2d": [500, 250]}', size) == (1000.0, 250.0)
    assert parse_point("(500,250)", size) == (1000.0, 250.0)  # UI-TARS, box tokens already stripped
    assert parse_point("[100, 100, 300, 300]", size) == (400.0, 200.0)  # box -> center
    assert parse_point("no coordinates", size) is None


def test_official_grounding_prompts_read_their_answer_formats():
    size, image = (2000, 1000), Image.new("RGB", (64, 64))
    owl = '<tool_call>\n{"name": "computer_use", "arguments": {"action": "left_click", "coordinate": [500, 250]}}\n</tool_call>'
    assert GROUNDING_PROMPTS["guiowl"].point(owl, size) == (1000.0, 250.0)
    mai = '<grounding_think>The [10, 20] tab is not it.</grounding_think>\n<answer>\n{"coordinate": [500,250]}\n</answer>'
    assert GROUNDING_PROMPTS["maiui"].point(mai, size) == (1000.0, 250.0)  # the answer, not the reasoning
    assert GROUNDING_PROMPTS["venus"].point("[-1,-1]", size) is None  # refusal = miss
    mai_messages = GROUNDING_PROMPTS["maiui"].messages(image, "open  settings")
    assert [m["role"] for m in mai_messages] == ["system", "user"]
    assert [c["type"] for c in mai_messages[1]["content"]] == ["text", "image"]
    assert "open settings.." not in GROUNDING_PROMPTS["venus"].text("open settings.")  # template adds the "."
