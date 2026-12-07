"""S5 losses: group-relative advantages, per-step policy gradient + KL, router gradient.

Each step trains only the path it took:

- decide step: -A * log p(sampled label), with p the label softmax at the sampling
  temperature (the same restricted distribution as the decide readout), plus the
  exact KL(policy || reference) over the labels;
- reason step: -A * mean log p(sampled CoT tokens), plus the mean per-token k3 KL
  estimate on those tokens. Prompt tokens are never targets.

The reference is the same model with the RL LoRA disabled. The router term is
-A * log p_router(path taken) on every step.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from ddcu.model import prompts
from ddcu.model.backbone import Backbone
from ddcu.rl.config import RLConfig
from ddcu.rl.rollout import Step
from ddcu.rl.router import Router


def group_advantages(rewards: list[float], scale_by_std: bool = False) -> list[float]:
    """Reward minus the group mean, optionally divided by the group std (GRPO)."""
    r = torch.tensor(rewards, dtype=torch.float64)
    adv = r - r.mean()
    if scale_by_std and len(rewards) > 1:
        adv = adv / (r.std() + 1e-6)
    return adv.tolist()


def _policy_and_reference(model, inputs: dict, logits_to_keep: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Last `logits_to_keep` logits with the LoRA on (with grad) and off (no grad)."""
    with torch.no_grad(), model.disable_adapter():
        ref = model(**inputs, logits_to_keep=logits_to_keep).logits[0].float()
    return model(**inputs, logits_to_keep=logits_to_keep).logits[0].float(), ref


def decide_logprobs(backbone: Backbone, step: Step, temperature: float) -> tuple[torch.Tensor, torch.Tensor]:
    """Log-probs over the step's choice labels: (policy, with grad; reference)."""
    inputs = backbone.encode(prompts.decide_messages(step.obs, step.choices), continue_final_message=True)
    label_ids = prompts.label_token_ids(backbone.tokenizer, step.choices)
    logits, ref = _policy_and_reference(backbone.model, inputs, 1)
    return ((logits[-1, label_ids] / temperature).log_softmax(-1),
            (ref[-1, label_ids] / temperature).log_softmax(-1))


def reason_logprobs(backbone: Backbone, step: Step, temperature: float) -> tuple[torch.Tensor, torch.Tensor]:
    """Log-probs of the sampled CoT tokens, one per generated token: (policy, with grad; reference)."""
    inputs = dict(backbone.encode(prompts.reason_messages(step.obs, step.choices)))
    generated = torch.tensor([step.generated], device=inputs["input_ids"].device)
    n = generated.shape[1]
    inputs["input_ids"] = torch.cat([inputs["input_ids"], generated], dim=1)
    inputs["attention_mask"] = torch.cat([inputs["attention_mask"], torch.ones_like(generated)], dim=1)
    inputs["mm_token_type_ids"] = torch.cat([inputs["mm_token_type_ids"], torch.zeros_like(generated)], dim=1)
    # Logits at positions prompt_end-1 .. end-2 predict the n generated tokens.
    logits, ref = _policy_and_reference(backbone.model, inputs, n + 1)
    targets = generated[0, :, None]

    def token_logprobs(z: torch.Tensor) -> torch.Tensor:
        return (z[:-1] / temperature).log_softmax(-1).gather(-1, targets).squeeze(-1)

    return token_logprobs(logits), token_logprobs(ref)


def step_loss(backbone: Backbone, step: Step, advantage: float, config: RLConfig) -> tuple[torch.Tensor, float]:
    """Policy-gradient + KL loss for one step's chosen path, and the KL value."""
    if step.path == "decide":
        logp, ref = decide_logprobs(backbone, step, config.decide_temperature)
        pg = -advantage * logp[step.label]
        kl = (logp.exp() * (logp - ref)).sum()
    else:
        logp, ref = reason_logprobs(backbone, step, config.reason_temperature)
        pg = -advantage * logp.mean()
        log_ratio = ref - logp
        kl = (log_ratio.exp() - log_ratio - 1).mean()  # k3 estimator, >= 0
    return pg + config.kl_coef * kl, kl.item()


def router_loss(router: Router, steps: list[Step], advantages: list[float]) -> tuple[torch.Tensor, float]:
    """Mean -w * A * log p_router(path taken) over the steps, and the mean router entropy.

    w = p_router(path) / p_sampled(path) corrects for forced reasoning (min_reason_prob).
    """
    logits = router(torch.stack([s.hidden for s in steps]), torch.stack([s.features for s in steps]))
    took_reason = torch.tensor([float(s.path == "reason") for s in steps])
    log_prob = -F.binary_cross_entropy_with_logits(logits, took_reason, reduction="none")
    p = torch.sigmoid(logits.detach())
    entropy = -(p * p.clamp_min(1e-12).log() + (1 - p) * (1 - p).clamp_min(1e-12).log())
    weights = torch.tensor([
        s.reason_prob / s.sample_prob if s.path == "reason" else (1 - s.reason_prob) / (1 - s.sample_prob)
        for s in steps
    ])
    advantages = torch.tensor(advantages, dtype=torch.float32) * weights
    return -(advantages * log_prob).mean(), float(entropy.mean())
