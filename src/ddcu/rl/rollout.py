"""On-policy S5 rollouts: the router samples a path per step, the path samples an answer.

Every step runs the decide readout first (the router reads its hidden state and
confidence features). Then:

- decide: sample a choice from softmax(label logits / decide_temperature);
- reason: sample a CoT with plain temperature sampling (no top-k/top-p, so the
  loss can recompute exact log-probs), then read `Answer: <label>` from it. With
  no parseable answer, the action falls back to the greedy conditioned readout,
  as at inference (`ddcu.model.reason`); the CoT tokens are still trained on.

A group is `len(envs)` episodes from the same (task, seed). They run in lockstep:
the model acts for every live episode in turn (GPU work is sequential), then all
browsers step in parallel threads.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

import torch

from ddcu.model import prompts
from ddcu.model.backbone import Backbone
from ddcu.model.decide import label_readout
from ddcu.model.reason import _find_answer, conditioned_readout
from ddcu.rl.config import RLConfig
from ddcu.rl.router import Router, router_inputs
from ddcu.types import Action, ActionType, Observation, Path


@dataclass
class Step:
    obs: Observation
    choices: list[prompts.Choice]
    hidden: torch.Tensor  # router inputs, CPU
    features: torch.Tensor
    reason_prob: float  # router p(reason) when sampled
    path: Path
    action: Action
    label: int | None = None  # decide: index of the sampled choice
    generated: list[int] = field(default_factory=list)  # reason: sampled token ids (incl. <|im_end|>)
    logprob: float = 0.0  # sampling log-prob of the label (decide) or the summed CoT tokens (reason)
    sample_prob: float | None = None  # p(reason) actually used; None = reason_prob

    def __post_init__(self):
        if self.sample_prob is None:
            self.sample_prob = self.reason_prob


@dataclass
class Episode:
    task: str
    seed: int
    steps: list[Step] = field(default_factory=list)
    raw_reward: float = 0.0

    @property
    def success(self) -> bool:
        return self.raw_reward >= 1.0

    @property
    def tokens(self) -> int:
        return sum(len(s.generated) for s in self.steps)


def episode_reward(episode: Episode, config: RLConfig) -> float:
    """success * (1 - costs). Costs only discount successes: charged on failures too,
    they would reward giving up early (answering DONE) in groups where nothing succeeds."""
    cost = config.token_cost * episode.tokens + config.step_cost * len(episode.steps)
    return float(episode.success) * (1.0 - cost)


@torch.no_grad()
def sample_reason(backbone: Backbone, obs: Observation, choices: list[prompts.Choice],
                  config: RLConfig) -> tuple[Action, list[int], float]:
    """(action, sampled token ids, their summed log-prob under logits / temperature)."""
    tokenizer = backbone.tokenizer
    inputs = backbone.encode(prompts.reason_messages(obs, choices))
    input_len = inputs["input_ids"].shape[1]
    out = backbone.model.generate(
        **inputs, max_new_tokens=config.max_new_tokens, do_sample=True,
        temperature=config.reason_temperature, top_k=0, top_p=1.0, repetition_penalty=1.0,
        output_logits=True, return_dict_in_generate=True,
    )
    generated = out.sequences[0, input_len:].tolist()
    logits = torch.stack([step_logits[0] for step_logits in out.logits]).float()
    logprob = (logits / config.reason_temperature).log_softmax(-1)[
        torch.arange(len(generated)), torch.tensor(generated, device=logits.device)].sum()

    label_ids = prompts.label_token_ids(tokenizer, choices)
    k = _find_answer(tokenizer, generated, label_ids)
    if k is not None:
        action = choices[label_ids.index(generated[k])].action
    else:
        reasoning = tokenizer.decode(generated, skip_special_tokens=True)
        action = conditioned_readout(backbone, obs, reasoning).best[0].action
    return action, generated, float(logprob)


@torch.no_grad()
def sample_step(backbone: Backbone, router: Router, obs: Observation, config: RLConfig) -> Step:
    choices = prompts.build_choices(obs, backbone.tokenizer)
    readout = label_readout(backbone, prompts.decide_messages(obs, choices), choices, with_hidden=True)
    hidden, features = router_inputs(readout, obs)
    reason_prob = float(torch.sigmoid(router(hidden, features)))
    step = Step(obs, choices, hidden, features, reason_prob, "decide", choices[0].action)

    step.sample_prob = max(reason_prob, config.min_reason_prob)
    if torch.rand(()) < step.sample_prob:
        step.path = "reason"
        step.action, step.generated, step.logprob = sample_reason(backbone, obs, choices, config)
    else:
        log_probs = (readout.logits / config.decide_temperature).log_softmax(-1)
        step.label = int(torch.multinomial(log_probs.exp(), 1))
        step.action, step.logprob = choices[step.label].action, float(log_probs[step.label])
    return step


def run_group(backbone: Backbone, router: Router, envs: list, task: str, seed: int,
              config: RLConfig) -> list[Episode]:
    """One episode per env, all from `env.reset(task, seed)`. An episode ends when the
    task terminates, the policy answers DONE, or after `config.max_steps` actions
    (as in `ddcu.eval.rollout.run_episode`)."""
    episodes = [Episode(task, seed) for _ in envs]
    with ThreadPoolExecutor(len(envs)) as pool:
        obs = list(pool.map(lambda env: env.reset(task, seed), envs))
        live = list(range(len(envs)))
        for _ in range(config.max_steps):
            if not live:
                break
            steps = [sample_step(backbone, router, obs[i], config) for i in live]
            results = list(pool.map(lambda i, step: envs[i].step(step.action), live, steps))
            still_live = []
            for i, step, (next_obs, reward, terminated, truncated, _) in zip(live, steps, results):
                episodes[i].steps.append(step)
                episodes[i].raw_reward = reward
                if not (terminated or truncated or step.action.type == ActionType.DONE):
                    obs[i] = next_obs
                    still_live.append(i)
            live = still_live
    return episodes
