"""Reason path: generate chain-of-thought, then read the same typed answer."""

from __future__ import annotations

import time

import torch

from ddcu.model import prompts
from ddcu.model.backbone import Backbone
from ddcu.model.decide import Readout, label_readout
from ddcu.types import Decision, Observation


def conditioned_readout(backbone: Backbone, obs: Observation, reasoning: str) -> Readout:
    """Label distribution after the given reasoning plus "Answer:".

    This is the post-reasoning answer distribution that gets distilled into the
    decide readout.
    """
    choices = prompts.build_choices(obs, backbone.tokenizer)
    return label_readout(backbone, prompts.conditioned_messages(obs, choices, reasoning), choices)


def _find_answer(tokenizer, generated: list[int], label_ids: list[int]) -> int | None:
    """Position of the last label token that directly follows "Answer:"."""
    label_set = set(label_ids)
    for k in range(len(generated) - 1, -1, -1):
        if generated[k] in label_set:
            before = tokenizer.decode(generated[max(0, k - 4):k])
            if before.rstrip().endswith(prompts.ANSWER_PREFIX):
                return k
    return None


@torch.no_grad()
def reason(backbone: Backbone, obs: Observation, max_new_tokens: int = 256) -> Decision:
    start = time.perf_counter()
    tokenizer = backbone.tokenizer
    choices = prompts.build_choices(obs, tokenizer)
    label_ids = prompts.label_token_ids(tokenizer, choices)

    inputs = backbone.encode(prompts.reason_messages(obs, choices))
    input_len = inputs["input_ids"].shape[1]
    out = backbone.model.generate(
        **inputs,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        temperature=None,
        top_p=None,
        top_k=None,
        output_logits=True,
        return_dict_in_generate=True,
    )
    generated = out.sequences[0, input_len:].tolist()
    reasoning = tokenizer.decode(generated, skip_special_tokens=True)
    input_tokens = input_len
    visual_tokens = backbone.visual_tokens(inputs)

    k = _find_answer(tokenizer, generated, label_ids)
    if k is not None:
        probs = out.logits[k][0, label_ids].float().softmax(-1).cpu()
        i = label_ids.index(generated[k])
        action, confidence = choices[i].action, float(probs[i])
        choice_probs = {c.description: float(q) for c, q in zip(choices, probs.tolist())}
    else:
        # No parseable final answer (e.g. ran out of tokens): read the answer
        # from the distribution conditioned on whatever reasoning was produced.
        readout = conditioned_readout(backbone, obs, reasoning)
        choice, confidence = readout.best
        action = choice.action
        input_tokens += readout.input_tokens
        choice_probs = readout.as_dict()

    return Decision(
        action=action,
        confidence=confidence,
        path="reason",
        reasoning=reasoning,
        tokens_generated=len(generated),
        input_tokens=input_tokens,
        visual_tokens=visual_tokens,
        latency_s=time.perf_counter() - start,
        choice_probs=choice_probs,
    )
