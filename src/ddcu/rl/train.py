"""S5 RL: GRPO-style policy gradient over both paths and the router, in MiniWoB++.

Each update samples `groups` (task, seed) pairs from the training seeds, runs
`group_size` on-policy episodes per pair (`ddcu.rl.rollout`), scores each episode

    reward = success * (1 - token_cost * generated tokens - step_cost * steps),

and takes one optimizer step on reward - group mean (`ddcu.rl.loss`). Because the
step is on-policy (one gradient step per batch of fresh rollouts), no importance
ratio or clipping is needed; a KL penalty to the frozen starting model (the RL LoRA
disabled) keeps the policy close to SFT. Steps whose advantage is zero (all episodes
in the group scored the same) carry no policy gradient and are skipped, which saves
most of the backward passes on easy tasks.

Checkpoints go to `<out_dir>/update<N>/` and `<out_dir>/last/`: the RL LoRA adapter,
`router.pt` and `rl_config.json` (which names the base model, so
`load_rl_policy` can rebuild the policy for evaluation).
"""

from __future__ import annotations

import dataclasses
import json
import random
import time
from collections.abc import Callable
from pathlib import Path
from statistics import mean

import torch
from peft import PeftModel

from ddcu.env.miniwob_env import MiniWoBEnv
from ddcu.gate.model import Gate
from ddcu.model.backbone import Backbone, BackboneConfig
from ddcu.rl.config import RLConfig
from ddcu.rl.loss import group_advantages, router_loss, step_loss
from ddcu.rl.rollout import Episode, episode_reward, run_group
from ddcu.rl.router import Router
from ddcu.train.s1 import _log
from ddcu.train.sft import add_lora


def load_policy(config: RLConfig) -> Backbone:
    """Backbone (SFT adapter merged, if any) with a fresh trainable LoRA as `backbone.model`."""
    backbone = Backbone(BackboneConfig(model_id=config.model_id, adapter_path=config.adapter, device=config.device))
    model = backbone.model.requires_grad_(False)
    if config.grad_checkpointing:
        model.activation_checkpointing_enable({"use_reentrant": False})
    backbone.model = add_lora(model, config)
    return backbone


def make_router(backbone: Backbone, config: RLConfig) -> Router:
    return Router(backbone.model.config.text_config.hidden_size,
                  gate=Gate.load(config.gate) if config.gate else None,
                  init_reason_prob=config.init_reason_prob)


def update(backbone: Backbone, router: Router, optimizer, groups: list[list[Episode]],
           config: RLConfig) -> dict:
    """One gradient step on a batch of groups; returns loss stats."""
    steps, advantages = [], []
    for group in groups:
        for episode, adv in zip(group, group_advantages([episode_reward(e, config) for e in group],
                                                        config.scale_by_std)):
            steps += episode.steps
            advantages += [adv] * len(episode.steps)

    optimizer.zero_grad(set_to_none=True)
    backbone.model.train()
    kls = {"decide": [], "reason": []}
    for step, adv in zip(steps, advantages):
        if abs(adv) < 1e-9:
            continue
        loss, kl = step_loss(backbone, step, adv, config)
        (loss / len(steps)).backward()
        kls[step.path].append(kl)
    backbone.model.eval()
    r_loss, entropy = router_loss(router, steps, advantages)
    r_loss.backward()

    lora_params = [p for p in backbone.model.parameters() if p.requires_grad]
    grad_norm = torch.nn.utils.clip_grad_norm_(lora_params, config.max_grad_norm)
    torch.nn.utils.clip_grad_norm_(router.parameters(), config.max_grad_norm)
    optimizer.step()
    return {
        "trained_steps": sum(map(len, kls.values())),
        "kl_decide": mean(kls["decide"]) if kls["decide"] else 0.0,
        "kl_reason": mean(kls["reason"]) if kls["reason"] else 0.0,
        "router_loss": r_loss.item(),
        "router_entropy": entropy,
        "grad_norm": float(grad_norm),
    }


def rollout_stats(groups: list[list[Episode]], config: RLConfig) -> dict:
    episodes = [e for g in groups for e in g]
    steps = [s for e in episodes for s in e.steps]
    return {
        "success_rate": mean(e.success for e in episodes),
        "reward": mean(episode_reward(e, config) for e in episodes),
        "steps_per_episode": mean(len(e.steps) for e in episodes),
        "tokens_per_episode": mean(e.tokens for e in episodes),
        "reason_fraction": mean(s.path == "reason" for s in steps) if steps else 0.0,
        "mean_reason_prob": mean(s.reason_prob for s in steps) if steps else 0.0,
        "groups": [{"task": g[0].task, "seed": g[0].seed, "successes": sum(e.success for e in g),
                    "reason_steps": sum(s.path == "reason" for e in g for s in e.steps)} for g in groups],
    }


def save_checkpoint(path: Path, backbone: Backbone, router: Router, config: RLConfig, update_n: int) -> None:
    path.mkdir(parents=True, exist_ok=True)
    backbone.model.save_pretrained(path / "adapter")
    router.save(path / "router.pt")
    run = {k: str(v) if isinstance(v, Path) else v for k, v in dataclasses.asdict(config).items()}
    (path / "rl_config.json").write_text(json.dumps({**run, "update": update_n}, indent=2))


def load_rl_policy(checkpoint: Path, decide_temperature: float = 1.0, device: str = "cuda") -> tuple[Backbone, Router]:
    """Inference backbone with the base model, SFT adapter and RL adapter all merged, plus the router."""
    run = json.loads((Path(checkpoint) / "rl_config.json").read_text())
    backbone = Backbone(BackboneConfig(model_id=run["model_id"], adapter_path=run["adapter"],
                                       decide_temperature=decide_temperature, device=device))
    backbone.model = PeftModel.from_pretrained(backbone.model, Path(checkpoint) / "adapter").merge_and_unload().eval()
    return backbone, Router.load(Path(checkpoint) / "router.pt")


def train(config: RLConfig, env_factory: Callable = MiniWoBEnv,
          on_save: Callable[[], None] | None = None) -> tuple[Backbone, Router]:
    """`env_factory()` makes one environment per group member; `on_save` runs after
    every checkpoint (e.g. a Modal volume commit)."""
    torch.manual_seed(config.seed)
    rng = random.Random(config.seed)
    backbone = load_policy(config)
    backbone.model.eval()
    router = make_router(backbone, config)
    optimizer = torch.optim.AdamW([
        {"params": [p for p in backbone.model.parameters() if p.requires_grad], "lr": config.lr},
        {"params": list(router.parameters()), "lr": config.router_lr},
    ], weight_decay=0.0)

    def save(name: str, update_n: int) -> None:
        save_checkpoint(config.out_dir / name, backbone, router, config, update_n)
        if on_save:
            on_save()

    config.out_dir.mkdir(parents=True, exist_ok=True)
    envs = [env_factory() for _ in range(config.group_size)]
    start = time.perf_counter()
    try:
        with open(config.out_dir / "metrics.jsonl", "a") as metrics_file:
            for update_n in range(1, config.updates + 1):
                t0 = time.perf_counter()
                # Task-major order reuses each browser across groups of the same task.
                pairs = sorted((rng.choice(config.tasks), rng.randrange(config.seed_pool))
                               for _ in range(config.groups))
                groups = [run_group(backbone, router, envs, task, seed, config) for task, seed in pairs]
                t1 = time.perf_counter()
                record = {"update": update_n, **rollout_stats(groups, config),
                          **update(backbone, router, optimizer, groups, config),
                          "rollout_s": t1 - t0, "update_s": time.perf_counter() - t1,
                          "elapsed_s": time.perf_counter() - start}
                if torch.cuda.is_available() and config.device.startswith("cuda"):
                    record["max_mem_gib"] = torch.cuda.max_memory_allocated() / 2**30
                _log(record, metrics_file)
                if update_n % config.save_every == 0:
                    save(f"update{update_n}", update_n)
        save("last", config.updates)
    finally:
        for env in envs:
            env.close()
    return backbone, router
