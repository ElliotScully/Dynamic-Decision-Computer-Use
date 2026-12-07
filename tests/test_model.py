import pytest
import torch
from transformers import AutoTokenizer

from ddcu.model import prompts
from ddcu.model.synthetic import synthetic_observation
from ddcu.types import Action, ActionType, Candidate

MODEL_ID = "Qwen/Qwen3-VL-2B-Instruct"
needs_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


def test_labels_are_distinct_single_tokens_for_large_screens():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    obs = synthetic_observation(text_options=["a", "b", "c"])
    obs.candidates = [
        Candidate(
            index=i, ref=i, role="input_text" if i % 4 == 0 else "button", text=str(i),
            bbox=(0, 0, 1, 1), editable=i % 4 == 0,
        )
        for i in range(60)
    ]
    choices = prompts.build_choices(obs, tokenizer)

    assert len(choices) == 60 + 15 * 3 + 1
    ids = prompts.label_token_ids(tokenizer, choices)
    assert len(set(ids)) == len(choices)


@pytest.fixture(scope="module")
def backbone():
    from ddcu.model.backbone import Backbone

    return Backbone()


@needs_cuda
def test_decide_readout_is_a_distribution_over_valid_choices(backbone):
    from ddcu.model.decide import decide, decide_readout

    obs = synthetic_observation('Enter "Alice" in the text box.', text_options=["Alice", "Bob"])
    readout = decide_readout(backbone, obs)
    assert readout.probs.shape == (len(readout.choices),)
    assert readout.probs.sum().item() == pytest.approx(1.0, abs=1e-4)
    assert readout.visual_tokens > 0

    decision = decide(backbone, obs)
    assert decision.path == "decide"
    assert decision.action in [c.action for c in readout.choices]
    assert 0.0 < decision.confidence <= 1.0
    assert decision.tokens_generated == 0


@needs_cuda
def test_reason_parses_final_answer_on_synthetic_screen(backbone):
    from ddcu.model.reason import reason

    decision = reason(backbone, synthetic_observation("Click the Submit button."), max_new_tokens=256)
    assert prompts.ANSWER_PREFIX in decision.reasoning
    assert decision.action == Action(ActionType.CLICK, candidate=2)
    assert decision.tokens_generated > 0
    assert decision.latency_s > 0


@needs_cuda
def test_reason_falls_back_to_conditioned_readout_when_cut_off(backbone):
    from ddcu.model.reason import reason

    obs = synthetic_observation("Click the Submit button.")
    decision = reason(backbone, obs, max_new_tokens=4)
    choices = prompts.build_choices(obs, backbone.tokenizer)
    assert prompts.ANSWER_PREFIX not in decision.reasoning
    assert decision.action in [c.action for c in choices]
    assert decision.tokens_generated == 4
