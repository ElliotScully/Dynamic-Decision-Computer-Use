# Brief: a novel combined decide/plan architecture for a small computer-use agent

## Goal
Design a computer-use agent built only from models we train ourselves, with no runtime escalation to
outside models. It should match Claude Haiku 5.5 task success on GUI tasks while keeping average
per-step latency far lower: about 0.1 s on easy steps, and more compute only on hard ones. The end
use is full computer use of real apps (web, desktop, mobile) to **test them and find UI bugs**. That
needs exploration, an expected-vs-actual judgement after each action, and reproducible bug reports.

The planning and decision computation does **not** have to happen in language tokens. Iterative
latent computation is explicitly welcome:
- recurrent or looped refinement in hidden space
- learned halting
- latent world models
- energy- or diffusion-style action refinement
- slot or object memory
- predictive-coding "surprise"

The aim is one truly combined system in which deciding, planning, verifying and bug-judging are a
single mechanism whose compute scales with step difficulty, not a pipeline of separate models.

## Budget and hardware
- About $55 of Modal GPU credit left (H100 is about $4/h; A10 about $1.1/h).
- One local RTX 5060 with 8 GB.
- Training data may come only from permissively licensed models (for example Qwen3.8-27B,
  Apache-2.0). It may not come from Claude, GPT or Gemini outputs, and not from Liquid d1 outputs.

## What exists (repo: /mnt/Primary/Projects/Dynamic-Decision-Computer-Use)
Read `docs/results.md` for full numbers and `SPEC.md` for the original design. Code is in `src/ddcu/`.

**Backbone and heads**
- Qwen3-VL-2B-Instruct backbone with LoRA.
- S1 learned screen tokenizer: a scorer that keeps about 1/3 of the visual tokens.
- S2 mid-training: pointer head, screen parsing, and a world-model head.
- Decide readout: one forward pass, then a one-token choice over candidate elements, for example
  "B: click 'Submit'".
- Reason path: chain of thought, then `Answer:`.
- Calibrated gate and RL router choosing decide vs reason. GRPO RL on MiniWoB.

**Data**
- About 3.4k teacher steps on MiniWoB.
- Mind2Web real-web steps.
- OS-Atlas grounding replay.

**Results so far, on 100 episodes of held-out MiniWoB tasks**
- Our 2B decide: 46% at 0.10 s/step.
- d1.3-ultra, an outside decision model: 67%.
- Our 2B plus a lazy Qwen3.8-27B planner that writes subgoals only when our model is unsure:
  72% (31/38 on the episodes where Haiku scored 32/38), median 0.13 s and mean 1.4 s.
- Haiku 5.5: about 84%, at 13–18 s/step.

**Negative results**
- Text chain-of-thought at 2B does not help (decide 47% vs reason 43%).
- RL learns to stop reasoning.
- The local model is often confidently wrong on unseen tasks.
- It ignores subgoals it was never trained on.
- Most real-web errors are lookalike-element mix-ups.

**Grounding:** ScreenSpot-v2 about 86% (UI-Venus-1.5-2B reports 92.8%).

**Ideas already floated:**
- propose → verify on lookalikes
- two-clock planner/actor
- app graphs with macros
- zoom when unsure
- world-model lookahead with surprise as a bug signal
- latent recurrence

Go beyond these, or combine them into one mechanism.

## What to deliver
Write your answer to `docs/research/<your-name>.md` (sol.md / neon.md / opus.md). Do not edit any
other file and do not start training jobs. Include:
1. **The architecture,** concretely: modules, tensor flow, where the iteration happens, how
   halting/compute scaling works, how planning state persists across steps, and how a bug verdict
   falls out of it.
2. **Training recipe:** objectives, data sources and how to get labels within the licence rules,
   staging from our existing checkpoints, and expected GPU-hours and cost. Say what fits in $55 and
   what would need more.
3. **The smallest experiment** (≤ $10) that would tell us early whether the core idea works, with
   the metric and the go/no-go threshold.
4. **Risks and the closest prior work** (papers or models), and why this design could beat
   "small VLM + text CoT".
5. **Expected latency profile:** easy, medium and hard steps on an H100 and on the 8 GB local GPU.

Be bold but concrete; we will build the best-supported design.
