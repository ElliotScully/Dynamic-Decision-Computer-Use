"""S3 SFT data: trace records -> decide and reason examples, text records -> text examples.

Records come from `ddcu.teacher.export` (teacher sessions) and `ddcu.train.traces`
(self rollouts); both have the same fields plus `source`. Every record gives two
examples, built with export's message builders so prompts match inference exactly:

- decide: the decide prompt plus `Answer: <label>`. The only target is the label
  token, scored by cross-entropy over the choice-label tokens only (see sft.py).
- reason: the reason prompt plus `<reasoning>\\nAnswer: <label><|im_end|>`. Every
  assistant token is a full-vocabulary LM target, including <|im_end|> so the model
  learns to stop after the answer.

Text records (`"kind": "text"`) are generic replay, e.g. real-screen grounding in
Qwen3-VL's native point format (`scripts/prepare_replay.py`), mixed in so SFT keeps
abilities the choice-label targets would otherwise overwrite:

    {"kind": "text", "image": "data/...", "prompt": "...", "target": "...",
     "source": "grounding", "task": "<val split key>"}

- text: one user turn (image + prompt) plus `<target><|im_end|>`, with the same
  full-vocabulary targets as reason.

Accessibility dropout: with probability `a11y_dropout` an example's element list
keeps only each element's index and center, `[3] @(80,112)`; role, text, hint and
checked/focused state are removed. The choices (which only name indices and typed
text) stay identical, and the center points the model at the element on the
screenshot, so the answer has to come from reading the screen.

With `with_spans` (looped-workspace training, ddcu.model.loop), decide examples also carry
`spans`: each choice's token spans (`ddcu.model.spans`), counted from the sequence end.
"""

from __future__ import annotations

import json
import random
import zlib
from concurrent.futures import ThreadPoolExecutor
from collections import Counter
from functools import partial
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset, RandomSampler, Sampler, WeightedRandomSampler

from ddcu.model.backbone import encode_messages
from ddcu.model.prompts import element_line, label_token_ids
from ddcu.model.spans import choice_spans
from ddcu.teacher.export import decide_sft_messages, reason_sft_messages, record_choices, record_observation
from ddcu.types import Candidate

KINDS = ("decide", "reason", "text")
IGNORE = -100  # label value for positions without a target


# --- records -----------------------------------------------------------------

def is_text(record: dict) -> bool:
    return record.get("kind") == "text"


def load_records(paths: list[Path], data_root: Path = Path(".")) -> list[dict]:
    """Records from every existing JSONL file; image paths resolved against `data_root`."""
    records = []
    for path in paths:
        if not Path(path).exists():
            print(f"skipping missing traces file {path}")
            continue
        for line in Path(path).read_text().splitlines():
            if line.strip():
                record = json.loads(line)
                key = "image" if is_text(record) else "screenshot"
                record = {**record, key: str(Path(data_root) / record[key])}
                if record.get("previous_screenshot"):
                    record["previous_screenshot"] = str(Path(data_root) / record["previous_screenshot"])
                records.append(record)
    return records


def is_val(record: dict, val_percent: int) -> bool:
    """Hold out whole (task, seed) episodes, the same way for every source; text records by task."""
    key = record["task"] if is_text(record) else f"{record['task']}_{record['seed']}"
    return zlib.crc32(key.encode()) % 100 < val_percent


def split_records(records: list[dict], val_percent: int) -> tuple[list[dict], list[dict]]:
    train = [r for r in records if not is_val(r, val_percent)]
    val = [r for r in records if is_val(r, val_percent)]
    return train, val


# --- accessibility dropout ---------------------------------------------------

def hidden_element_line(c: Candidate) -> str:
    x0, y0, x1, y1 = c.bbox
    return f"[{c.index}] @({(x0 + x1) / 2:.0f},{(y0 + y1) / 2:.0f})"


def hide_element_text(messages: list[dict], candidates: list[Candidate]) -> list[dict]:
    """Same messages with the element list reduced to indices and centers."""
    if not candidates:
        return messages
    user, *rest = messages
    *media, text = user["content"]
    full = "\n".join(element_line(c) for c in candidates)
    hidden = "\n".join(hidden_element_line(c) for c in candidates)
    old, new = f"Elements on screen:\n{full}\n\n", f"Elements on screen:\n{hidden}\n\n"
    assert old in text["text"], "prompt layout changed; update hide_element_text"
    user = {**user, "content": [*media, {**text, "text": text["text"].replace(old, new, 1)}]}
    return [user, *rest]


# --- examples ----------------------------------------------------------------

def _assistant_start(tokenizer, input_ids: list[int]) -> int:
    """Index of the first assistant content token (after the last `<|im_start|>assistant\\n`)."""
    im_start = tokenizer.convert_tokens_to_ids("<|im_start|>")
    k = len(input_ids) - 1 - input_ids[::-1].index(im_start)
    assert tokenizer.decode(input_ids[k + 1:k + 3]) == "assistant\n"
    return k + 3


def _encode(processor, messages: list[dict], close_turn: bool) -> dict:
    """Sequence tensors (unbatched) plus image tensors; `close_turn` appends <|im_end|>."""
    inputs = encode_messages(processor, messages, continue_final_message=True)
    input_ids = inputs["input_ids"][0]
    attention_mask = inputs["attention_mask"][0]
    mm_token_type_ids = inputs["mm_token_type_ids"][0]
    if close_turn:  # so the model learns to stop after the answer
        im_end = processor.tokenizer.convert_tokens_to_ids("<|im_end|>")
        input_ids = torch.cat([input_ids, input_ids.new_tensor([im_end])])
        attention_mask = torch.cat([attention_mask, attention_mask.new_ones(1)])
        mm_token_type_ids = torch.cat([mm_token_type_ids, mm_token_type_ids.new_zeros(1)])
    return {"input_ids": input_ids, "attention_mask": attention_mask, "mm_token_type_ids": mm_token_type_ids,
            "pixel_values": inputs["pixel_values"], "image_grid_thw": inputs["image_grid_thw"]}


def _assistant_labels(tokenizer, input_ids: torch.Tensor) -> torch.Tensor:
    """Every assistant token is a target; IGNORE before the assistant turn."""
    labels = torch.full_like(input_ids, IGNORE)
    start = _assistant_start(tokenizer, input_ids.tolist())
    labels[start:] = input_ids[start:]
    return labels


def text_messages(record: dict) -> list[dict]:
    image = Image.open(record["image"]).convert("RGB")
    return [{"role": "user", "content": [{"type": "image", "image": image}, {"type": "text", "text": record["prompt"]}]},
            {"role": "assistant", "content": [{"type": "text", "text": record["target"]}]}]


def encode_text_example(processor, record: dict) -> dict:
    """A text record: targets are the target tokens and <|im_end|>; no choice answer.

    `answer_offset`, `label_ids` and `target` are placeholders (None, empty, None) so
    text examples collate with decide and reason ones.
    """
    item = _encode(processor, text_messages(record), close_turn=True)
    labels = _assistant_labels(processor.tokenizer, item["input_ids"])
    return {**item, "labels": labels, "answer_offset": None, "label_ids": torch.zeros(0, dtype=torch.long),
            "target": None, "kind": "text"}


def encode_example(processor, record: dict, kind: str, hide_elements: bool = False, with_spans: bool = False) -> dict:
    """Model inputs (batch of one, unbatched tensors) plus targets for one record and kind.

    `labels` holds the target token at each target position (IGNORE elsewhere);
    `answer_offset` is the label token's index from the end (-1 decide, -2 reason),
    `label_ids` the choice-label token ids and `target` the correct choice's index.
    `with_spans` adds `spans` to decide examples.
    """
    if kind == "text":
        return encode_text_example(processor, record)
    tokenizer = processor.tokenizer
    build = decide_sft_messages if kind == "decide" else reason_sft_messages
    messages = build(record, tokenizer)
    obs = record_observation(record)
    if hide_elements:
        messages = hide_element_text(messages, obs.candidates)
    item = _encode(processor, messages, close_turn=kind == "reason")
    input_ids = item["input_ids"]

    choices = record_choices(record, obs, tokenizer)
    label_ids = label_token_ids(tokenizer, choices)
    target = next(i for i, c in enumerate(choices) if c.label == record["label"])
    answer_offset = -1 if kind == "decide" else -2
    assert input_ids[answer_offset] == label_ids[target], "answer label is not where expected"

    if kind == "decide":
        labels = torch.full_like(input_ids, IGNORE)
        labels[-1] = input_ids[-1]
    else:
        labels = _assistant_labels(tokenizer, input_ids)
    example = {
        **item,
        "labels": labels,
        "answer_offset": answer_offset,
        "label_ids": torch.tensor(label_ids),
        "target": target,
        "kind": kind,
    }
    if with_spans and kind == "decide":
        example["spans"] = choice_spans(processor, messages, input_ids, choices, [c.index for c in obs.candidates])
    return example


def _record_kinds(record: dict, kinds: tuple[str, ...]) -> list[str]:
    """The example kinds a record gives: text records "text"; trace records decide and,
    if they have reasoning (Mind2Web records do not), reason."""
    if is_text(record):
        return ["text"] if "text" in kinds else []
    return [k for k in kinds if k == "decide" or (k == "reason" and record["reasoning"].strip())]


class SFTDataset(Dataset):
    """Every (record, kind) pair, encoded on access; dropout is drawn per access."""

    def __init__(self, records: list[dict], processor, kinds: tuple[str, ...] = KINDS, a11y_dropout: float = 0.0,
                 with_spans: bool = False):
        self.items = [(record, kind) for record in records for kind in _record_kinds(record, kinds)]
        self.processor = processor
        self.a11y_dropout = a11y_dropout
        self.with_spans = with_spans

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, i: int) -> dict:
        record, kind = self.items[i]
        hide = self.a11y_dropout > 0 and float(torch.rand(())) < self.a11y_dropout
        return encode_example(self.processor, record, kind, hide, self.with_spans)


def collate(items: list[dict], pad_token_id: int) -> dict:
    """Left-pad (sequences all end at the last position) and stack images.

    `label_ids`, `target`, `answer_offset`, `kind` and (if any example has them) `spans`
    stay per-sample lists.
    """
    length = max(item["input_ids"].numel() for item in items)

    def left_pad(key: str, value: int) -> torch.Tensor:
        return torch.stack([
            torch.cat([item[key].new_full((length - item[key].numel(),), value), item[key]]) for item in items
        ])

    spans = {"spans": [item.get("spans") for item in items]} if any("spans" in item for item in items) else {}
    return {
        **spans,
        "input_ids": left_pad("input_ids", pad_token_id),
        "attention_mask": left_pad("attention_mask", 0),
        "mm_token_type_ids": left_pad("mm_token_type_ids", 0),
        "labels": left_pad("labels", IGNORE),
        "pixel_values": torch.cat([item["pixel_values"] for item in items]),
        "image_grid_thw": torch.cat([item["image_grid_thw"] for item in items]),
        **{key: [item[key] for item in items] for key in ("label_ids", "target", "answer_offset", "kind")},
    }


def parse_source_weights(pairs: list[str]) -> dict[str, float]:
    """["teacher=1", "grounding=0.5"] -> {"teacher": 1.0, "grounding": 0.5}."""
    weights = {}
    for pair in pairs:
        source, sep, value = pair.partition("=")
        if not sep:
            raise ValueError(f"source weight {pair!r} is not source=weight")
        weights[source] = float(value)
    return weights


def source_sampler(dataset: SFTDataset, source_weights: dict[str, float], seed: int = 0) -> WeightedRandomSampler:
    """Draws examples with replacement, each with its record source's weight (1 if unlisted).

    Weights are per example, relative to uniform: `grounding=0.5` makes each grounding
    example half as likely as an unlisted one.
    """
    sources = Counter(record["source"] for record, _ in dataset.items)
    unknown = set(source_weights) - set(sources)
    if unknown:
        raise ValueError(f"source weights for {sorted(unknown)}, but the records only have {sorted(sources)}")
    weights = [source_weights.get(record["source"], 1.0) for record, _ in dataset.items]
    generator = torch.Generator().manual_seed(seed)
    return WeightedRandomSampler(weights, num_samples=len(weights), replacement=True, generator=generator)


def image_sizes(paths: list[str], threads: int = 32) -> dict[str, tuple[int, int]]:
    """Width and height of each image, from its header (no decoding); (0, 0) when unreadable.
    Threads, because on a network volume each open waits on I/O."""
    def size(path: str) -> tuple[int, int]:
        try:
            with Image.open(path) as image:
                return image.size
        except OSError:
            return 0, 0

    unique = sorted(set(paths))
    with ThreadPoolExecutor(threads) as pool:
        return dict(zip(unique, pool.map(size, unique)))


MAX_VISUAL_TOKENS = 1024  # the processor's resize cap (BackboneConfig.max_pixels / 32^2)


def approx_length(record: dict, kind: str, sizes: dict[str, tuple[int, int]]) -> float:
    """A rough token count, only for grouping examples of similar length into a batch: screen
    tokens (32 x 32 pixels each after merging, capped) plus the prompt text at ~3.5 characters a token."""
    width, height = sizes.get(record.get("screenshot") or record.get("image", ""), (0, 0))
    text = len(str(record.get("observation", ""))) + len(str(record.get("choices", "")))
    text += len(record.get("reasoning", "")) if kind == "reason" else 0
    text += len(str(record.get("target", ""))) + len(str(record.get("prompt", "")))
    visual = min(width * height / 1024, MAX_VISUAL_TOKENS)
    if record.get("previous_screenshot"):
        visual *= 1.25  # the previous screen is shown at half size
    return visual + text / 3.5


class LengthGroupedBatches(Sampler):
    """Batches of similar length from a sampler's draws: each pool of `pool` batches is sorted
    by length, cut into batches, and the batches shuffled. Less left-padding per batch, the
    same examples drawn."""

    def __init__(self, sampler, lengths: list[float], batch_size: int, pool: int = 50, seed: int = 0):
        self.sampler, self.lengths, self.batch_size, self.pool = sampler, lengths, batch_size, pool
        self.rng = random.Random(seed)

    def __len__(self) -> int:
        return len(self.sampler) // self.batch_size

    def __iter__(self):
        draws = list(self.sampler)
        size = self.batch_size * self.pool
        for start in range(0, len(draws) - self.batch_size + 1, size):
            chunk = sorted(draws[start:start + size], key=self.lengths.__getitem__)
            batches = [chunk[i:i + self.batch_size] for i in range(0, len(chunk) - self.batch_size + 1, self.batch_size)]
            self.rng.shuffle(batches)
            yield from batches


def make_loader(dataset: SFTDataset, batch_size: int, shuffle: bool, num_workers: int = 2,
                sampler: WeightedRandomSampler | None = None, group_by_length: bool = False) -> DataLoader:
    """`sampler` (training only) replaces shuffling. `group_by_length` (training, batch > 1)
    batches examples of similar length (LengthGroupedBatches)."""
    collate_fn = partial(collate, pad_token_id=dataset.processor.tokenizer.pad_token_id)
    if group_by_length and shuffle and batch_size > 1:
        base = sampler or RandomSampler(dataset)
        sizes = image_sizes([record.get("screenshot") or record.get("image", "") for record, _ in dataset.items])
        lengths = [approx_length(record, kind, sizes) for record, kind in dataset.items]
        batches = LengthGroupedBatches(base, lengths, batch_size, seed=int(torch.randint(1 << 30, ())))
        return DataLoader(dataset, batch_sampler=batches, num_workers=num_workers, collate_fn=collate_fn)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle and sampler is None,
        sampler=sampler,
        drop_last=shuffle and len(dataset) >= batch_size,
        num_workers=num_workers,
        collate_fn=collate_fn,
    )
