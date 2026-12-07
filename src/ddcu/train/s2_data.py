"""S2 examples from saved screens: grounding, screen parsing and world-model pairs.

All labels come from the saved DOM candidates (data/screens/<split>/<task>_<seed>_<step>.json):

- grounding: a referring phrase for one candidate ("the button \"Submit\"", "the checkbox
  next to \"USa\"") -> the candidate's bbox center. Phrases that match more than one
  element on the screen are dropped.
- parsing: screenshot -> every candidate as a `prompts.element_line`, one per line.
- world model: screen k + the action taken from it -> screen k+1 of the same episode. The
  action text names the target by its `element_line` (role, text, position) when the
  structured action is stored ("action" in the JSON). Older collections fall back to
  screen k+1's last history line (`describe_action`), which can't tell apart elements
  with the same role and text, e.g. two unlabelled checkboxes.

Real-screen grounding (`ManifestGroundingDataset`) reads a grounding manifest
(`ddcu.data.grounding`: screenshot, instruction, bbox) instead, with the instruction
quoted as the phrase. It feeds the same Box-head loss, as its own S2 task
("real_grounding") so MiniWoB grounding stays unchanged.

Every batch is left-padded, so position -1 is the query position (the assistant header).
"""

from __future__ import annotations

import json
import random
from functools import partial
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from ddcu.data.grounding import read_manifest
from ddcu.env.miniwob_env import describe_action
from ddcu.env.storage import load_action, load_observation, observation_from_dict
from ddcu.model.backbone import encode_messages
from ddcu.model.heads import bbox_center
from ddcu.model.prompts import element_line
from ddcu.types import Action, Candidate, Observation

TASKS = ("grounding", "parsing", "world_model")

GROUNDING_PROMPT = "Where is {phrase} on the screen? Point to it."
PARSING_PROMPT = 'List the elements on this screen, one per line, as `[index] role "text" @(x,y)` plus their state.'
WORLD_MODEL_PROMPT = "Task: {task}\nAction: {action}\nWhat will the screen look like next?"

ROLE_WORDS = {
    "button": "button",
    "a": "link",
    "input_text": "text field",
    "input_password": "password field",
    "input_checkbox": "checkbox",
    "input_radio": "radio button",
    "textarea": "text area",
}
NEIGHBOR_ROLES = {"input_text", "input_password", "input_checkbox", "input_radio", "textarea"}  # named by a nearby label
MAX_PHRASE_TEXT = 40

SEQ_KEYS = ("input_ids", "attention_mask", "mm_token_type_ids", "labels")
IMAGE_KEYS = ("pixel_values", "image_grid_thw", "next_pixel_values", "next_image_grid_thw")


def _quote(text: str) -> str:
    text = " ".join(text.split())
    return '"' + (text if len(text) <= MAX_PHRASE_TEXT else text[:MAX_PHRASE_TEXT] + "...") + '"'


def _phrases(c: Candidate, candidates: list[Candidate]) -> list[str]:
    role = ROLE_WORDS.get(c.role, "text" if c.text else "element")
    if c.text:
        return [f"the {role} {_quote(c.text)}", _quote(c.text)]
    if c.role in NEIGHBOR_ROLES:
        labelled = [o for o in candidates if o.text and o is not c]
        if labelled:
            cx, cy = bbox_center(c.bbox)
            near = min(labelled, key=lambda o: (bbox_center(o.bbox)[0] - cx) ** 2 + (bbox_center(o.bbox)[1] - cy) ** 2)
            return [f"the {role} next to {_quote(near.text)}"]
    if c.hint:
        return [f'the {role} with class "{c.hint}"']
    return []


def referring_phrases(candidates: list[Candidate], width: float, height: float) -> dict[int, list[str]]:
    """Candidate index -> phrases that name only that candidate; unnamable candidates are left out."""
    per_candidate = {c.index: _phrases(c, candidates) for c in candidates}
    counts: dict[str, int] = {}
    for phrases in per_candidate.values():
        for p in set(phrases):
            counts[p] = counts.get(p, 0) + 1
    out = {}
    for c in candidates:
        x0, y0, x1, y1 = c.bbox
        cx, cy = bbox_center(c.bbox)
        if x1 - x0 < 1 or y1 - y0 < 1 or not (0 <= cx < width and 0 <= cy < height):
            continue
        unique = [p for p in per_candidate[c.index] if counts[p] == 1]
        if unique:
            out[c.index] = unique
    return out


def _user(image: Image.Image, text: str) -> dict:
    return {"role": "user", "content": [{"type": "image", "image": image}, {"type": "text", "text": text}]}


def _sequence(inputs: dict) -> dict:
    """Batch-of-one processor output -> 1-D sequence tensors plus the image tensors."""
    item = {k: inputs[k][0] for k in ("input_ids", "attention_mask", "mm_token_type_ids")}
    item.update(pixel_values=inputs["pixel_values"], image_grid_thw=inputs["image_grid_thw"])
    return item


def encode_query(processor, image: Image.Image, text: str) -> dict:
    """Screenshot + text, ending with the assistant header (the query position)."""
    return _sequence(encode_messages(processor, [_user(image, text)]))


def encode_answer(processor, obs: Observation, text: str, answer: str, max_answer_tokens: int) -> dict:
    """Screenshot + text + assistant `answer`, with LM labels on the answer tokens only."""
    messages = [_user(obs.screenshot, text), {"role": "assistant", "content": [{"type": "text", "text": answer}]}]
    inputs = processor.apply_chat_template(
        messages, tokenize=True, return_dict=True, return_tensors="pt", add_generation_prompt=False
    )
    item = _sequence(inputs)
    ids = item["input_ids"].tolist()
    header = processor.tokenizer.encode("<|im_start|>assistant\n", add_special_tokens=False)
    start = max(i for i in range(len(ids) - len(header) + 1) if ids[i : i + len(header)] == header) + len(header)
    im_end = processor.tokenizer.convert_tokens_to_ids("<|im_end|>")
    end = min(ids.index(im_end, start) + 1, start + max_answer_tokens)  # drop the "\n" after <|im_end|>
    for key in ("input_ids", "attention_mask", "mm_token_type_ids"):
        item[key] = item[key][:end]
    labels = item["input_ids"].clone()
    labels[:start] = -100
    item["labels"] = labels
    return item


def _read(path: Path) -> dict:
    return json.loads(path.read_text())


class GroundingDataset(Dataset):
    """One item per (observation, nameable candidate). Train picks a random phrase, val the first."""

    def __init__(self, paths: list[Path], processor, train: bool):
        self.processor, self.train = processor, train
        self.items = []  # (path, candidate index, phrases)
        for path in paths:
            candidates = observation_from_dict(_read(path), screenshot=None).candidates
            size = Image.open(path.with_suffix(".png")).size  # reads only the header
            for index, phrases in referring_phrases(candidates, *size).items():
                self.items.append((path, index, phrases))

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, i: int) -> dict:
        path, index, phrases = self.items[i]
        obs = load_observation(path)
        phrase = random.choice(phrases) if self.train else phrases[0]
        item = encode_query(self.processor, obs.screenshot, GROUNDING_PROMPT.format(phrase=phrase))
        bbox = obs.candidates[index].bbox
        item.update(image_size=obs.screenshot.size, bbox=bbox, point=bbox_center(bbox), phrase=phrase, name=path.stem)
        return item


def quote_instruction(instruction: str) -> str:
    """A manifest instruction as a grounding phrase: quoted like MiniWoB element text, not truncated."""
    return '"' + " ".join(instruction.split()) + '"'


class ManifestGroundingDataset(Dataset):
    """Grounding examples from a manifest of real screenshots (one item per row)."""

    def __init__(self, manifest: Path, processor, limit: int | None = None):
        self.rows = read_manifest(manifest, limit)
        self.processor = processor

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, i: int) -> dict:
        row = self.rows[i]
        image = Image.open(row["image"]).convert("RGB")
        phrase = quote_instruction(row["phrase"])
        item = encode_query(self.processor, image, GROUNDING_PROMPT.format(phrase=phrase))
        bbox = tuple(row["bbox"])
        item.update(image_size=image.size, bbox=bbox, point=bbox_center(bbox), phrase=phrase,
                    name=Path(row["image"]).stem, platform=row["platform"], data_type=row["data_type"])
        return item


class ParsingDataset(Dataset):
    def __init__(self, paths: list[Path], processor, max_answer_tokens: int):
        self.paths = [p for p in paths if _read(p)["candidates"]]
        self.processor, self.max_answer_tokens = processor, max_answer_tokens

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, i: int) -> dict:
        obs = load_observation(self.paths[i])
        answer = "\n".join(element_line(c) for c in obs.candidates)
        item = encode_answer(self.processor, obs, PARSING_PROMPT, answer, self.max_answer_tokens)
        item["name"] = self.paths[i].stem
        return item


def consecutive_pairs(paths: list[Path]) -> list[tuple[Path, Path]]:
    """(step k, step k+1) of the same episode, where k+1's history ends with k's action."""
    by_stem = {p.stem: p for p in paths}
    pairs = []
    for path in paths:
        episode, step = path.stem.rsplit("_", 1)
        nxt = by_stem.get(f"{episode}_{int(step) + 1}")
        if nxt is not None and len(_read(nxt).get("history", [])) == int(step) + 1:
            pairs.append((path, nxt))
    return pairs


def action_text(action: Action, obs: Observation) -> str:
    """`describe_action` wording, with every element written as its `element_line`."""
    return describe_action(action, obs.candidates, describe=element_line)


class WorldModelDataset(Dataset):
    def __init__(self, paths: list[Path], processor):
        self.pairs = consecutive_pairs(paths)
        self.processor = processor

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, i: int) -> dict:
        path, next_path = self.pairs[i]
        obs, nxt = load_observation(path), load_observation(next_path)
        stored = load_action(path)
        action = action_text(stored, obs) if stored is not None else nxt.history[-1]
        item = encode_query(self.processor, obs.screenshot, WORLD_MODEL_PROMPT.format(task=obs.task, action=action))
        image = self.processor.image_processor(images=[nxt.screenshot], return_tensors="pt")
        item.update(next_pixel_values=image["pixel_values"], next_image_grid_thw=image["image_grid_thw"],
                    action=action, name=path.stem)
        return item


def collate(items: list[dict], pad_token_id: int) -> dict:
    """Left-pad sequence tensors, concatenate image tensors, keep everything else as lists."""
    length = max(item["input_ids"].numel() for item in items)
    pad = {"input_ids": pad_token_id, "attention_mask": 0, "mm_token_type_ids": 0, "labels": -100}
    batch = {}
    for key in items[0]:
        values = [item[key] for item in items]
        if key in SEQ_KEYS:
            batch[key] = torch.stack([torch.cat([v.new_full((length - v.numel(),), pad[key]), v]) for v in values])
        elif key in IMAGE_KEYS:
            batch[key] = torch.cat(values)
        else:
            batch[key] = values
    return batch


def observation_paths(root: Path, limit: int | None = None) -> list[Path]:
    paths = sorted(Path(root).glob("*.json"))[:limit]
    if not paths:
        raise FileNotFoundError(f"no observations under {root}")
    return paths


def make_datasets(root: Path, processor, train: bool, limit: int | None, max_answer_tokens: int) -> dict[str, Dataset]:
    paths = observation_paths(root, limit)
    return {
        "grounding": GroundingDataset(paths, processor, train),
        "parsing": ParsingDataset(paths, processor, max_answer_tokens),
        "world_model": WorldModelDataset(paths, processor),
    }


def make_loader(dataset: Dataset, processor, batch_size: int, shuffle: bool, num_workers: int = 2) -> DataLoader:
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        drop_last=shuffle,
        num_workers=num_workers,
        collate_fn=partial(collate, pad_token_id=processor.tokenizer.pad_token_id),
    )


def mixed_batches(loaders: dict[str, DataLoader], weights: dict[str, float], seed: int):
    """Endless (task, batch) stream: each batch comes from one task, drawn with probability ∝ weight."""
    rng = random.Random(seed)
    tasks = [t for t in loaders if weights.get(t, 0) > 0]
    iterators = {t: iter(loaders[t]) for t in tasks}
    while True:
        task = rng.choices(tasks, weights=[weights[t] for t in tasks])[0]
        try:
            batch = next(iterators[task])
        except StopIteration:
            iterators[task] = iter(loaders[task])
            batch = next(iterators[task])
        yield task, batch


def to_device(batch: dict, device, dtype: torch.dtype) -> dict:
    """Tensors to `device`; pixel values also take the backbone dtype."""
    moved = {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in batch.items()}
    for key in ("pixel_values", "next_pixel_values"):
        if key in moved:
            moved[key] = moved[key].to(dtype)
    return moved
