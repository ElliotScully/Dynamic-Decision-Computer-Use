# Synthesis of the three architecture memos (2026-12-03)

Memos: [sol.md](sol.md), [neon.md](neon.md), [opus.md](opus.md). Brief: [brief.md](brief.md).

## Where all three agree
- **Encode once, iterate in latent space.**
  - The 2B backbone reads the screen and task once per step: one prefill, with the KV cache kept.
  - Extra compute is a small recurrent block refining a few workspace tokens against that cache.
  - Each extra round costs about one decode step (~5–7 ms on the 5060, ~1 ms on an H100), not a re-read.
  - None of the three wants text chain-of-thought.
- **Each round must bring new evidence.** Looping alone mostly helps a model use what it already
  knows, not add knowledge (Ouro, Huginn, and our own flat CoT result). The evidence each round can
  bring in:
  - the features of the top-2 lookalike candidates;
  - the predicted effect of each top candidate;
  - optionally, a zoomed crop.
- **Commit an expectation before acting.**
  - The chosen action's predicted effect (where the screen should change, and how) is saved.
  - At the next step, the residual against the real screen ("surprise") is fed back into the
    workspace. It forces more rounds, updates the plan, and drives a verdict head:
    ok / agent mistake / app bug (type).
  - This makes bug detection a by-product of acting rather than a separate model.
- **Plan slots carry over between steps.**
  - 4 latent slots persist from step to step.
  - In training they are taught to decode the Qwen3.8-27B subgoals (`data/subgoals/`).
  - At runtime no planner is called.
- **Simple halting.** Stop when the argmax is stable and the margin is high, and force more rounds
  after surprise. 2026 evidence says learned halting gates barely adapt, so the controller only
  combines readable signals.
- **Bug labels come from programmatic fault injection** into MiniWoB-style pages (dead button,
  wrong target, stale state, overlay, wrong navigation), which makes them exact.

## Where they differ
| | Sol | Opus (ECHO) | Neon (PRW) |
|---|---|---|---|
| Loop | separate small block on cached features, 4 action branches each rolled out | 6 middle layers (12–17) of the backbone, reused | last 6 layers (22–27) + loop-LoRA |
| Halting | learned value-of-computation, fitted backward | MLP over stability, margin and surprise | PonderNet + policy/world-model disagreement |
| Pilot | frozen SFT-d features, $9.48 | two matched H100 runs (K=1 control vs K~U{1..6}), ~$7.5 | 1,500-step stage 0, $5.70 |

## Decision
Build Opus's pilot first. It is the only design whose control isolates the loop: the same tokens,
parameters and data, with only K changing. It also starts as exactly the current model
(K=1, zero-init injection). Sol's frozen-feature branch rollouts and Neon's precision-weighted
surprise are kept for stage B.

Order:
1. **SFT-e:** subgoal following, our own planner, hard negatives, honest values, grounding replay.
   It becomes the pilot's starting point.
2. **Free pre-checks on the 5060:**
   - Measure layer angles to pick the block.
   - Test whether the untrained model tolerates a double loop.
3. **Pilot runs (~$7.5):** go/no-go per opus.md §3.3.
4. **Bug-injection environment,** which also serves as the UI-testing benchmark. Then the surprise
   AUROC check, then stage B.

## Honest expectation
Opus estimates 58–65% held-out MiniWoB within budget, from our own models only. That is not
Haiku's ~84%. Closing the rest needs more and more varied training tasks (an app factory) and
likely a 4B backbone, which is more than the remaining $55.
