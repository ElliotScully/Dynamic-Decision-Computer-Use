"""ECHO looped workspace on the tiny random backbone: the K=1 invariant, live loop paths, choice spans."""

import pytest
import torch

from ddcu.model import prompts
from ddcu.model.backbone import Backbone, BackboneConfig, encode_messages, load_processor
from ddcu.model.decide import decide_readout, loop_readout
from ddcu.model.loop import LoopConfig, LoopWorkspace, stable
from ddcu.model.spans import choice_spans
from ddcu.model.synthetic import synthetic_observation
from ddcu.train.model import tiny_qwen3vl
from ddcu.train.sft_data import hide_element_text

# prelude = layer 0, block = layer 1, coda = layer 2
CONFIG = LoopConfig(start=1, layers=1, think=4, evidence=2, evidence_layer=0)


@pytest.fixture(scope="module")
def processor():
    return load_processor(BackboneConfig())


@pytest.fixture(scope="module")
def backbone(processor, tmp_path_factory):
    model_dir = tmp_path_factory.mktemp("tiny3")
    tiny_qwen3vl(num_layers=3).save_pretrained(model_dir)
    processor.save_pretrained(model_dir)
    backbone = Backbone(BackboneConfig(model_id=str(model_dir), device="cpu"))
    backbone.model.float()  # compare in float32, where only summation order differs
    return backbone


@pytest.fixture
def obs():
    return synthetic_observation('Enter "Alice" in the text box.', text_options=["Alice"])


def test_one_iteration_with_zero_injection_is_the_decide_readout(backbone, obs):
    torch.manual_seed(0)
    workspace = LoopWorkspace.for_model(backbone.model, CONFIG)
    decide = decide_readout(backbone, obs)
    looped, used = loop_readout(backbone, workspace, obs, iterations=1)
    assert used == 1
    torch.testing.assert_close(looped.logits, decide.logits, atol=1e-5, rtol=1e-5)


def test_iterations_gates_and_evidence_change_the_readout(backbone, obs):
    torch.manual_seed(0)
    workspace = LoopWorkspace.for_model(backbone.model, CONFIG)
    k1 = loop_readout(backbone, workspace, obs, 1)[0].logits
    k3 = loop_readout(backbone, workspace, obs, 3)[0].logits
    assert not torch.allclose(k1, k3)  # the block runs again even untrained

    with torch.no_grad():
        workspace.gates.fill_(0.5)
        gated_k1 = loop_readout(backbone, workspace, obs, 1)[0].logits
        gated_k3 = loop_readout(backbone, workspace, obs, 3)[0].logits
        torch.nn.init.normal_(workspace.inject_up, std=1.0)
        injected_k3 = loop_readout(backbone, workspace, obs, 3)[0].logits
    assert not torch.allclose(gated_k1, k1)  # R reads the think and evidence slots
    assert not torch.allclose(injected_k3, gated_k3)  # point evidence reaches R


def test_stability_halting():
    sure, unsure, other = torch.tensor([4.0, 0.0, 0.0]), torch.tensor([0.5, 0.0, 0.0]), torch.tensor([0.0, 4.0, 0.0])
    assert not stable([[sure]])
    assert stable([[sure], [sure]])
    assert not stable([[other], [sure]])  # argmax moved
    assert not stable([[unsure], [unsure]])  # margin below 0.5


@pytest.mark.parametrize("hidden", [False, True])
def test_choice_spans_cover_the_choice_and_element_lines(processor, obs, hidden):
    choices = prompts.build_choices(obs, processor.tokenizer)
    messages = prompts.decide_messages(obs, choices)
    if hidden:
        messages = hide_element_text(messages, obs.candidates)
    ids = encode_messages(processor, messages, continue_final_message=True)["input_ids"][0]
    spans = choice_spans(processor, messages, ids, choices, [c.index for c in obs.candidates])

    def text(ranges):
        return [processor.tokenizer.decode(ids[len(ids) + s:len(ids) + e]).strip() for s, e in ranges]

    typing = next(i for i, c in enumerate(choices) if c.action.text == "Alice")
    element = "[0] @(80,75)" if hidden else '[0] input_text "" @(80,75)'
    assert text(spans[typing]) == [f'{choices[typing].label}: type "Alice" into [0]', element]
    assert text(spans[-1]) == [f"{choices[-1].label}: done (task is complete)"]
