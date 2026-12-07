"""S5 RL on CPU with a tiny random backbone and a stub environment."""

import pytest
import torch

from ddcu.gate.features import FEATURE_NAMES
from ddcu.gate.model import Gate
from ddcu.model import prompts
from ddcu.model.backbone import BackboneConfig, load_processor
from ddcu.model.decide import label_readout
from ddcu.model.policies import RouterPolicy
from ddcu.model.synthetic import synthetic_observation
from ddcu.rl.config import RLConfig
from ddcu.rl.loss import decide_logprobs, group_advantages, reason_logprobs, router_loss, step_loss
from ddcu.rl.rollout import Episode, Step, episode_reward, sample_step
from ddcu.rl.router import Router
from ddcu.rl.train import load_policy, load_rl_policy, make_router, train
from ddcu.train.model import tiny_qwen3vl
from ddcu.types import Action, ActionType

SUBMIT = Action(ActionType.CLICK, candidate=2)  # the synthetic screen's Submit button


@pytest.fixture(scope="module")
def tiny_dir(tmp_path_factory):
    path = tmp_path_factory.mktemp("tiny")
    tiny_qwen3vl().to(torch.bfloat16).save_pretrained(path)
    load_processor(BackboneConfig()).save_pretrained(path)
    return path


def _config(tiny_dir, tmp_path, **overrides) -> RLConfig:
    defaults = dict(model_id=str(tiny_dir), device="cpu", grad_checkpointing=False, max_new_tokens=8,
                    tasks=["stub"], out_dir=tmp_path / "rl", save_every=1000)
    return RLConfig(**{**defaults, **overrides})


class StubEnv:
    """One-step task on the synthetic screen: success iff the action clicks Submit."""

    def reset(self, task, seed):
        return synthetic_observation()

    def step(self, action):
        return synthetic_observation(), 1.0 if action == SUBMIT else 0.0, True, False, {}

    def close(self):
        pass


def test_advantages_are_reward_minus_group_mean():
    assert group_advantages([1.0, 0.0, 0.0, 1.0]) == pytest.approx([0.5, -0.5, -0.5, 0.5])
    assert group_advantages([0.7, 0.7, 0.7]) == pytest.approx([0.0, 0.0, 0.0])
    scaled = group_advantages([1.0, 0.0, 0.0, 1.0], scale_by_std=True)
    assert scaled == pytest.approx([0.866, -0.866, -0.866, 0.866], abs=1e-3)

    step = Step(synthetic_observation(), [], torch.zeros(1), torch.zeros(1), 0.5, "reason", SUBMIT,
                generated=list(range(100)))
    episode = Episode("t", 0, steps=[step, step], raw_reward=1.0)
    config = RLConfig(token_cost=1e-3, step_cost=0.01)
    assert episode_reward(episode, config) == pytest.approx(1.0 - 0.2 - 0.02)
    episode.raw_reward = 0.0  # failures score 0 however cheap, so giving up early never pays
    assert episode_reward(episode, config) == 0.0


def test_loss_trains_exactly_the_sampled_tokens_of_the_chosen_path(tiny_dir, tmp_path):
    torch.manual_seed(0)
    config = _config(tiny_dir, tmp_path)
    backbone = load_policy(config)
    for name, param in backbone.model.named_parameters():
        if "lora_B" in name:  # make the policy differ from the reference
            torch.nn.init.normal_(param, std=0.1)
    backbone.model.eval()
    obs = synthetic_observation()
    always_reason = make_router(backbone, _config(tiny_dir, tmp_path, init_reason_prob=1 - 1e-6))
    always_decide = make_router(backbone, _config(tiny_dir, tmp_path, init_reason_prob=1e-6))

    reason_step = sample_step(backbone, always_reason, obs, config)
    assert reason_step.path == "reason" and reason_step.label is None
    logp, ref = reason_logprobs(backbone, reason_step, config.reason_temperature)
    # One target per sampled token, scored exactly as sampled: no prompt tokens, no shift.
    assert logp.shape == ref.shape == (len(reason_step.generated),)
    assert logp.sum().item() == pytest.approx(reason_step.logprob, abs=1e-2 * len(reason_step.generated))

    decide_step = sample_step(backbone, always_decide, obs, config)
    assert decide_step.path == "decide" and decide_step.generated == []
    logp, ref = decide_logprobs(backbone, decide_step, config.decide_temperature)
    assert logp.shape == (len(decide_step.choices),)
    assert logp[decide_step.label].item() == pytest.approx(decide_step.logprob, abs=1e-2)

    for step in (reason_step, decide_step):
        backbone.model.zero_grad()
        loss, kl = step_loss(backbone, step, advantage=1.0, config=config)
        loss.backward()
        assert kl > 0
        assert any(p.grad is not None and p.grad.abs().sum() > 0
                   for p in backbone.model.parameters() if p.requires_grad)


def _gate_on_max_prob() -> Gate:
    """Escalates when max_prob < 0.8."""
    names = list(FEATURE_NAMES)
    weights = [-50.0 if name == "max_prob" else 0.0 for name in names]
    return Gate(names, [0.0] * len(names), [1.0] * len(names), weights, 40.0, threshold=0.5)


def test_router_starts_as_the_gate_and_learns_from_advantages():
    gate = _gate_on_max_prob()
    router = Router(hidden_size=8, gate=gate)
    features = torch.zeros(2, len(FEATURE_NAMES))
    features[:, FEATURE_NAMES.index("max_prob")] = torch.tensor([0.95, 0.5])
    p = torch.sigmoid(router(torch.randn(2, 8), features))
    assert p[0] < 0.5 < p[1]  # gate.escalate is False for 0.95, True for 0.5

    # A reason step with positive advantage: the router's gradient raises p(reason).
    step = Step(synthetic_observation(), [], torch.randn(8), features[0], 0.1, "reason", SUBMIT)
    optimizer = torch.optim.SGD(router.parameters(), lr=0.1)
    before = float(torch.sigmoid(router(step.hidden, step.features)))
    loss, entropy = router_loss(router, [step], [1.0])
    loss.backward()
    assert router.mlp[-1].weight.grad.abs().sum() > 0 and entropy > 0
    optimizer.step()
    assert float(torch.sigmoid(router(step.hidden, step.features))) > before

    # Forced reasoning (sampled at 0.4 while the router said 0.1) is weighted down by 0.1/0.4.
    forced = Step(synthetic_observation(), [], step.hidden, step.features, 0.1, "reason", SUBMIT,
                  sample_prob=0.4)
    plain, _ = router_loss(router, [step], [1.0])
    weighted, _ = router_loss(router, [forced], [1.0])
    assert torch.isclose(weighted, plain * 0.25)


def test_updates_on_stub_env_raise_rewarded_action_probability(tiny_dir, tmp_path):
    config = _config(tiny_dir, tmp_path, groups=1, group_size=8, updates=4, lr=1e-2, kl_coef=0.0,
                     init_reason_prob=0.05, seed=0)
    obs = synthetic_observation()

    def p_submit(backbone) -> float:
        choices = prompts.build_choices(obs, backbone.tokenizer)
        readout = label_readout(backbone, prompts.decide_messages(obs, choices), choices)
        return float(readout.probs[[c.action for c in choices].index(SUBMIT)])

    before = p_submit(load_policy(config))  # LoRA starts at zero: the base model
    backbone, router = train(config, env_factory=StubEnv)
    after = p_submit(backbone)
    assert after > before + 0.1

    # The saved checkpoint rebuilds the same policy for evaluation.
    loaded, loaded_router = load_rl_policy(config.out_dir / "last", device="cpu")
    assert p_submit(loaded) == pytest.approx(after, abs=0.05)
    decision = RouterPolicy(loaded, loaded_router, max_new_tokens=8).act(obs)
    assert decision.action in [c.action for c in prompts.build_choices(obs, loaded.tokenizer)]
