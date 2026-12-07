"""Decide path: one forward pass, first-token readout over the choice labels."""

from __future__ import annotations

import time
from dataclasses import dataclass

import torch

from ddcu.model import prompts
from ddcu.model.backbone import Backbone, encode_messages
from ddcu.model.loop import LoopWorkspace, capture_context, run_loop, stable
from ddcu.model.spans import choice_spans
from ddcu.types import Decision, Observation


@dataclass
class Readout:
    """Distribution over typed choices read from the next-token logits."""

    choices: list[prompts.Choice]
    probs: torch.Tensor  # float32 on CPU, aligned with choices, sums to 1
    input_tokens: int
    visual_tokens: int
    logits: torch.Tensor | None = None  # raw label logits (before temperature), float32 on CPU
    hidden: torch.Tensor | None = None  # last-layer hidden state at the readout position, if asked for

    def as_dict(self) -> dict[str, float]:
        return {c.description: float(p) for c, p in zip(self.choices, self.probs.tolist())}

    @property
    def best(self) -> tuple[prompts.Choice, float]:
        i = int(self.probs.argmax())
        return self.choices[i], float(self.probs[i])


@torch.no_grad()
def label_readout(
    backbone: Backbone,
    messages: list[dict],
    choices: list[prompts.Choice],
    temperature: float = 1.0,
    with_hidden: bool = False,
) -> Readout:
    """Next-token distribution after a pre-filled "Answer:", restricted to labels.

    `temperature` divides the label logits before the softmax (S4 calibration).
    """
    inputs = backbone.encode(messages, continue_final_message=True)
    out = backbone.model(**inputs, logits_to_keep=1, output_hidden_states=with_hidden)
    label_ids = prompts.label_token_ids(backbone.tokenizer, choices)
    logits = out.logits[0, -1][label_ids].float().cpu()
    hidden = out.hidden_states[-1][0, -1].float().cpu() if with_hidden else None
    probs = (logits / temperature).softmax(-1)
    return Readout(choices, probs, inputs["input_ids"].shape[1], backbone.visual_tokens(inputs), logits, hidden)


def decide_readout(backbone: Backbone, obs: Observation, with_hidden: bool = False) -> Readout:
    choices = prompts.build_choices(obs, backbone.tokenizer)
    return label_readout(
        backbone, prompts.decide_messages(obs, choices), choices, backbone.config.decide_temperature, with_hidden
    )


@torch.no_grad()
def loop_readout(backbone: Backbone, workspace: LoopWorkspace, obs: Observation, iterations: int,
                 halt: bool = False) -> tuple[Readout, int]:
    """The decide readout through the looped workspace (ddcu.model.loop), after `iterations`
    iterations or, with `halt`, as soon as the answer is stable. Returns the iterations run."""
    choices = prompts.build_choices(obs, backbone.tokenizer)
    messages = prompts.decide_messages(obs, choices)
    raw = encode_messages(backbone.processor, messages, continue_final_message=True)
    spans = choice_spans(backbone.processor, messages, raw["input_ids"][0], choices,
                         [c.index for c in obs.candidates])
    inputs = raw.to(backbone.model.device) if backbone.scorer is None else backbone.encode(messages, True)
    with capture_context(backbone.model) as ctx:
        backbone.model(**inputs, logits_to_keep=1)
    label_ids = torch.tensor(prompts.label_token_ids(backbone.tokenizer, choices), device=backbone.model.device)
    temperature = backbone.config.decide_temperature
    stop = (lambda history: stable(history, temperature)) if halt else None
    history = run_loop(backbone.model, workspace, ctx, inputs["attention_mask"], [0], inputs["input_ids"].shape[1] - 1,
                       [label_ids], [spans], iterations, stop)
    logits = history[-1][0].cpu()
    readout = Readout(choices, (logits / temperature).softmax(-1), inputs["input_ids"].shape[1],
                      backbone.visual_tokens(inputs), logits)
    return readout, len(history)


def readout_decision(readout: Readout, latency_s: float) -> Decision:
    choice, prob = readout.best
    return Decision(
        action=choice.action,
        confidence=prob,
        path="decide",
        input_tokens=readout.input_tokens,
        visual_tokens=readout.visual_tokens,
        latency_s=latency_s,
        choice_probs=readout.as_dict(),
    )


def decide_with_readout(backbone: Backbone, obs: Observation) -> tuple[Decision, Readout]:
    start = time.perf_counter()
    readout = decide_readout(backbone, obs)
    return readout_decision(readout, time.perf_counter() - start), readout


def decide(backbone: Backbone, obs: Observation) -> Decision:
    return decide_with_readout(backbone, obs)[0]
