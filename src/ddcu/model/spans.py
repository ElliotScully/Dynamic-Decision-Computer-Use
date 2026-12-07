"""Token spans of each choice's lines in an encoded decide prompt (point evidence, ddcu.model.loop)."""

from __future__ import annotations

from bisect import bisect_left, bisect_right

import torch

from ddcu.model.prompts import Choice

ELEMENTS_HEADER = "\nElements on screen:\n"
CHOICES_HEADER = "\nChoices:\n"


def _line_ranges(text: str, choices: list[Choice], candidate_indices: list[int]) -> tuple[list, dict]:
    """Character ranges of each choice line and of each element line, by candidate index.

    Element lines are found by their `[i] ` prefix in candidate order, so the full and the
    accessibility-dropout forms both work and element text never has to match exactly.
    """
    choices_at = text.rindex(CHOICES_HEADER)
    cursor = choices_at + len(CHOICES_HEADER) - 1  # at the newline that precedes the first line
    choice_ranges = []
    for choice in choices:
        line = f"{choice.label}: {choice.description}"
        start = text.index("\n" + line, cursor) + 1
        choice_ranges.append((start, start + len(line)))
        cursor = start + len(line)

    elements_end = choices_at - 1  # the blank line before "Choices:"
    cursor = text.rindex(ELEMENTS_HEADER, 0, choices_at) + len(ELEMENTS_HEADER) - 1
    starts = []
    for index in candidate_indices:
        start = text.index(f"\n[{index}] ", cursor, elements_end) + 1
        starts.append((index, start))
        cursor = start
    ends = [start - 1 for _, start in starts[1:]] + [elements_end]
    element_ranges = {index: (start, end) for (index, start), end in zip(starts, ends)}
    return choice_ranges, element_ranges


def choice_spans(processor, messages: list[dict], input_ids: torch.Tensor, choices: list[Choice],
                 candidate_indices: list[int]) -> list[list[tuple[int, int]]]:
    """Per choice, [start, end) token ranges counted from the end of `input_ids` (so negative):
    its `<label>: <description>` line and the element line of each candidate it names.

    `messages` and `input_ids` are the decide prompt as `encode_messages(...,
    continue_final_message=True)` encoded it (one image, uncompressed).
    """
    ids = input_ids.tolist()
    image_id = processor.tokenizer.convert_tokens_to_ids(processor.image_token)
    text = processor.apply_chat_template(messages, tokenize=False, continue_final_message=True)
    assert text.count(processor.image_token) == 1, "decide prompts have exactly one image"
    text = text.replace(processor.image_token, processor.image_token * ids.count(image_id))
    encoded = processor.tokenizer(text, return_offsets_mapping=True, add_special_tokens=False)
    assert encoded["input_ids"] == ids, "prompt tokenization changed; update choice_spans"
    token_starts = [start for start, _ in encoded["offset_mapping"]]
    token_ends = [end for _, end in encoded["offset_mapping"]]

    def tokens(char_range: tuple[int, int]) -> tuple[int, int]:
        first = bisect_right(token_ends, char_range[0])  # first token ending after the range start
        last = bisect_left(token_starts, char_range[1])  # first token starting at or after its end
        return first - len(ids), last - len(ids)

    choice_ranges, element_ranges = _line_ranges(text, choices, candidate_indices)
    spans = []
    for choice, line in zip(choices, choice_ranges):
        named = [i for i in (choice.action.candidate, choice.action.target) if i in element_ranges]
        spans.append([tokens(line)] + [tokens(element_ranges[i]) for i in named])
    return spans
