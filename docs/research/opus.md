# ECHO: one looped workspace that decides, plans, verifies and judges bugs

Opus research answer to `docs/research/brief.md`. Date: 2026-12-03.

## 0. Summary

**The proposal.** Keep the SFT-d Qwen3-VL-2B and its one-pass decide readout as iteration 1. Add a
small **workspace** of about 20 latent tokens that a shared block of 6 middle layers can refine as
many times as a step needs. The screen and prompt are prefilled once into a KV cache. Each extra
iteration runs only the workspace tokens through the looped block, attending to that cache. On the
RTX 5060 an iteration costs about as much as decoding one token (~7 ms compiled), not a new
prefill.

Every iteration also brings in new evidence, so it is more than "thinking longer":
- **point:** pooled features of the two candidates currently in the lead. This is propose → verify
  on lookalikes.
- **imagine:** latent next-screen predictions for the top candidates. This is world-model lookahead.
- **look:** a zoomed crop, re-encoded. Only this op costs a real prefill.

**Persistent state.** Plan slots carry over from one step to the next, so planning state lives in
the same workspace. Before each action the model commits an **expectation**, a predicted change map
of the screen. On the next step, the residual between that expectation and the observed change is
fed back in as **surprise tokens**.

**One mechanism, four jobs.** Surprise raises the iteration budget, triggers plan-slot updates and
feeds a typed **verdict** readout (ok / my mistake / app bug of type X). Deciding, planning,
verifying and bug-judging are then one loop, one readout and one halting controller, and compute
scales with difficulty.

ECHO stands for **E**xpect, **C**heck, **H**alt, **O**bserve.

**What I expect, honestly.**
- Latent recurrence alone will not take a 2B from 46% to Haiku's 84% on unseen MiniWoB tasks.
- The design's main levers, in my order of expected size:
  1. distilling the 27B planner's subgoals and expectations into the plan slots, and training the
     actor to follow them (our planner run showed this is the main limit);
  2. lookalike verification by iteration;
  3. a licence-clean task-and-bug factory for diversity.
- Within $55, a realistic target is 58–65% held-out MiniWoB with no runtime escalation, at about
  0.13 s mean per step on MiniWoB-sized screens on the 5060. A working bug verdict is part of that
  target.
- Matching Haiku needs the factory scaled up and RL on many more apps (§2.6).

The core bet, that extra iterations buy accuracy on hard steps, can be tested for about $7.5 (§3).
If it fails, every other part of the design still stands without the loop.

---

## 1. Architecture

### 1.1 Why this shape (from our own results)

| Finding in `docs/results.md` | Design response |
|---|---|
| Text CoT at 2B doesn't help (decide 47% vs reason 43%); RL learns to stop reasoning | Deliberate in latent space with deep supervision on the answer, not in imitated text. 10 latent iterations cost less than 3 decoded tokens. |
| Local model is confidently wrong on unseen tasks (confidence gating leaves ~10 pp) | Halting does not trust one-pass confidence alone. It also uses answer stability across iterations, the imagined-outcome value, and plan novelty. A second, grounded signal (the expected change) checks the first. |
| Most real-web errors are lookalikes ("Last Name" for "First Name") | Each iteration re-reads the top-2 candidates' own features and regions (point evidence), so the loop compares them directly. |
| The 2B ignores `Current step` subgoals it never trained on | Plan slots are trained to hold the planner's subgoal (a decodable probe), and the action readout is trained conditioned on them. |
| The 27B planner names targets SFT-d can't find (72% vs 46%) | Distil the planner into plan slots offline (Apache-2.0 outputs). No runtime planner. |
| Learned exit gates in looped LMs barely adapt; post-hoc readouts match them ([2610.09013](https://arxiv.org/abs/2610.09013), [2607.20519](https://arxiv.org/abs/2607.20519), [2611.02333](https://arxiv.org/abs/2611.02333)) | Halting is a small controller over interpretable features (stability, margin, surprise). It is fitted on cost-sensitive labels, not a free scalar gate trained with an entropy prior. |
| Screen-only verifiers are fooled; transition verifiers work at 17 ms ([LGWM, 2610.11942](https://arxiv.org/abs/2610.11942)) | Bug judgement compares a predicted transition with the observed one in embedding space, not by asking for a text opinion. |

### 1.2 Modules

Backbone: Qwen3-VL-2B (28 LLM layers, D = 2048, 8 KV heads × 128, ViT out 2048), starting from the
SFT-d merged weights plus the S2-c heads.

1. **Encoder (once per step).**
   - Steps: ViT → S1 scorer (keep ~1/3 of visual tokens) → full 28-layer prefill over the context
     `[system, task, history, screen tokens, candidate list]`.
   - Outputs:
     - `KV_ctx`, the KV cache for all layers;
     - `H11`, layer-11 hidden states of each candidate line's tokens (kept for point evidence);
     - `v_t`, the EMA-ViT embedding of each kept screen token (the world-model space).
   - Context length N is about 1.1k tokens on real screens after S1, and about 650 on MiniWoB.
2. **Workspace `X` (W ≤ 26 tokens × D).** It is appended after the context as learned embeddings:
   - `P[4]`: plan slots. Carried across steps (§1.4).
   - `M[≤4]`: memory reads. Top-k retrieved (screen-key, action, outcome) records from this episode.
     These give exploration coverage and the "app graph" (§1.6).
   - `S[≤4]`: surprise tokens. Pooled residual of the last expectation (§1.5). Zero on step 1.
   - `E[2]`: point evidence. Refreshed every iteration.
   - `I[≤4]`: imagined outcomes for the top candidates. Refreshed every iteration.
   - `T[4]`: free think tokens.
   - `R`: action readout. This is the existing `Answer:` position, so the label-token readout is
     unchanged.
   - `V`: verdict readout.
3. **Prelude** (layers 0–11 at the default split), run once per step over `X` only, attending to
   `KV_ctx`.
4. **Loop block L** (6 contiguous middle layers; default 12–17).
   - Choosing the block: pick the region where the angle between consecutive layers' hidden states
     is flattest, as in [2611.33468](https://arxiv.org/abs/2611.33468). Measure it on SFT-d first
     (free, §3.0).
   - Weights are shared across iterations because they are the same layers. Each iteration attends
     to `KV_ctx` at layers 12–17 and to the workspace.
   - **Input injection:** `x_{k+1} = L(x_k + A·[x_k ; e_k])`. Here `e_k` is the iteration's new
     evidence, and A is linear and zero-initialised, as in Huginn and the TinyLLaVA retrofit.
   - With K = 1 and A = 0 the network is exactly SFT-d. The retrofit starts from our best
     checkpoint, not from a perturbed one.
5. **Coda** (layers 18–27), run on `R` and `V` after each iteration that may halt; with only 2
   tokens this is cheap. Heads:
   - **Choice:** label logits over candidate letters (existing readout) → `z_k(c)`.
   - **Pointer:** the existing Box head over screen tokens, for UIs with no candidates.
   - **Value:** `Val(P, Δ̂_c)`, the probability that the task still succeeds after action c.
   - **Verdict:** `{ok, my-mistake, bug:dead-control, bug:wrong-target, bug:wrong-state,
     bug:layout, bug:navigation, bug:other}`.
   - **Controller:** `{STOP, THINK, LOOK}` (§1.3).
6. **World-model head WM** (generalises the S2 `WorldModelHead`).
   - Input: the pooled `T` state plus an action embedding (the candidate line's `H11` span).
   - Output: a predicted per-token change `Δ̂ ∈ R^{n_kept × d_v}` (low-rank, d_v = 256 after
     projection) plus a pooled change.
   - Region-level output matters: the model has to say *where* the screen should change, not just
     how much.
   - Trained on predicted change rather than the next state, with an action-aware contrastive term.
     This avoids the identity shortcut reported in [LWAM, 2610.14228](https://arxiv.org/abs/2610.14228).

### 1.3 Tensor flow and where the iteration happens

```
step t:  screenshot ─ViT─S1─┐
         task, history, cands┴─► 28-layer prefill (once) ─► KV_ctx, H11, v_t
                                                     │
 X_0 = [P_t | M | S_t | E_0 | I_0 | T | R | V]  ─prelude(0–11)─► x_1
                                                     │
 ┌───────────────────── iteration k = 1..K ──────────┴───────────────────────┐
 │ x_k ─ L(12–17) attends KV_ctx ─► x_k'                                      │
 │ [R,V] ─ coda(18–27) ─► z_k(c), verdict_k, ctrl_k                           │
 │ energy  E_k(c) = −z_k(c) − β·Val(P, Δ̂_c)                                   │
 │ evidence for k+1:                                                          │
 │   point:   top-2 by E_k → pool H11 spans + Box-attention screen regions → E │
 │   imagine: Δ̂_c = WM(pool(T), act(c)) for top-4 c → project → I             │
 │   look (only if ctrl = LOOK): crop top region at 2×, ViT, prefill ~200     │
 │         tokens, append to KV_ctx                                           │
 │ x_{k+1} = x_k' + A·[x_k' ; E, I]                                           │
 │ halt if ctrl_k = STOP or k = K_max (8; 12 when surprise is high)           │
 └────────────────────────────────────────────────────────────────────────────┘
 act a_t = argmin_c E_K(c);   commit expectation Ê_t = Δ̂_{a_t};   P_{t+1} = Π(P_t')
```

Discrete candidates use **energy-style refinement**: each iteration re-scores the same candidates
with new evidence, and the decision is the minimum-energy candidate. For candidate-free UIs, the
"candidate" is the pointer distribution: LOOK zooms where the pointer mass is, and the next
iteration re-points inside the crop. "Zoom when unsure" therefore becomes an op inside the loop
rather than a separate mode.

**Halting controller.** A 2-layer MLP over:
- the entropy and margin of `softmax(z_k)`;
- `KL(p_k‖p_{k−1})` and the number of iterations the argmax has been stable;
- the value gap between the top-2 candidates;
- the step's global surprise `s_t`;
- plan novelty, the distance of `P_t` from previously executed plan states;
- k.

It outputs STOP, THINK or LOOK.
- **Training (offline):** run K_max on training states and label each k with a cost-sensitive
  target. STOP when the argmax at k equals the K_max argmax and is correct. THINK when a later
  iteration fixes it. LOOK when only the zoomed run fixes it.
- **Refinement:** in RL with a per-iteration cost λ and a LOOK cost of about 10λ.
- **Hard rules:**
  - K ≥ 4 when `s_t` is above threshold. A surprised agent may not act on reflex.
  - K = 1 is allowed when the plan says the step is routine and the argmax margin is high.

This follows the 2026 evidence that simple stability readouts beat learned gates. The controller
only learns how to combine them and when to pay for LOOK.

### 1.4 Planning state across steps (two clocks in one recurrent state)

- After the final iteration, the plan slots `P_t'` are projected back to input-embedding space by
  `Π` (linear) and become `P_{t+1}`. The workspace is therefore a recurrent state across steps.
  That is the slow clock; the iterations within a step are the fast clock.
- A change penalty `‖P_{t+1} − P_t‖²`, scaled by `(1 − σ(s_t))`, keeps plans stable unless surprise
  is high. Replanning then happens where a lazy planner would replan, but inside the same network.
- **Plan probe:** an auxiliary loss makes the LM decode, from `[task, P_t]` alone, the 27B planner's
  text `do: … | expect: …` for the current subgoal.
  - This gives the slots a meaning that can be supervised (Coconut-style: explicit text first,
    latent later).
  - It makes reports readable. At test time the probe is decoded only when writing a bug report,
    off the critical path.
- The action readout is trained with planner subgoals present in `P` (from the probe target) and
  with subgoals dropped (slots carried from the model's own previous step). This fixes "ignores
  subgoals" by making the subgoal an input the network was trained to use.

### 1.5 How a bug verdict falls out

1. Before acting at step t, commit `Ê_t = Δ̂_{a_t}` (where and how the screen should change) and
   store it in the episode log.
2. At step t+1, compute the observed change `Δ_t = std(v_{t+1}) − std(v_t)`, aligned by kept-token
   position, as in the existing WM target. Then compute:
   - the residual map `ρ = Δ_t − Ê_t`;
   - global surprise `s_t = ‖ρ‖ / scale`, using the EMA `delta_ms` already in the head;
   - the top-4 residual regions, pooled into `S`.
   These are vector operations on embeddings the encoder already computed, about 5 ms.
3. The same loop, now with surprise tokens and the K ≥ 4 floor, reads out `V` along with the next
   action. The verdict separates three cases:
   - **my-mistake:** I clicked a lookalike. The point evidence on the previous step's top-2 decides
     this; the next action is undo or retry.
   - **plan wrong:** the app behaved sensibly, but not as planned. The verdict is ok, and the plan
     slots update.
   - **app bug:** the app violated the affordance it showed, for example a button with no effect, a
     typed value echoed wrong, or a click that landed on another control's effect.
4. **Reproduce before reporting.** On an app-bug verdict, reset the app and replay the logged action
   prefix 3 times. Report only if the surprise recurs on at least 2 of 3 replays (see the flakiness
   problem in [WebTestPilot, 2602.11724](https://arxiv.org/abs/2602.11724)). The fast model makes
   replay cheap.
   - Optionally shorten the prefix by delta debugging.
   - The report holds the minimal action sequence, before/after screenshots, the expected-change
     and observed-change heat maps (from `Ê` and `Δ`), the decoded plan probe ("expected: …"),
     and the verdict type.

The world model acts as a learned **bug-free reference**. That matters: in the VLM-oracle study
([2501.09236](https://arxiv.org/abs/2501.09236)), bug-detection precision went from 34–50% to 100%
when a bug-free reference screenshot was supplied.

### 1.6 Exploration (test mode)

- The memory store is non-parametric: an episode-level table keyed by a pooled screen embedding
  that holds (action, expectation, residual, verdict).
- Retrieved records enter as `M` tokens. Candidates not yet tried at the current screen key get a
  `[new]` tag in their candidate line, so the existing readout can use it.
- Test mode is just an instruction ("Explore this app and report bugs"), plus an RL reward for new
  (screen key, action) pairs and confirmed bugs (§2.5).
- The table is the app graph. Macros (frequent action chains that reach a screen key) can be mined
  from it later without changing the model.

---

## 2. Training recipe

All runs start from `checkpoints/merged/sft-d` and the S2-c heads. LoRA r16 on all layers, as in
SFT-d. The loop block's LoRA is shared across iterations because it is the same layers.

### 2.1 Data and labels (licence-clean)

| Source | Gives | Licence path | Cost |
|---|---|---|---|
| Existing SFT-d mix (3.4k MiniWoB v2 teacher steps, Mind2Web train, OS-Atlas `point_2d` replay) | action labels, grounding replay | as now | $0 |
| **Planner distillation:** Qwen3.8-27B planner (existing `ddcu.model.planner`, lazy and eager) on the 74 train tasks, plus `do/expect` written for gold Mind2Web train actions | plan-probe text, subgoal-conditioned action pairs | Apache-2.0 outputs | ~4k steps, ~$5–8 OpenRouter |
| **Hard negatives:** cross-encoder top-30 on Mind2Web train (`scripts/rank_mind2web.py`) | lookalike candidate sets | own model | $0, local |
| **Transitions:** `collect_screens.py` (already stores action → next screen) with the local policy plus ε-random actions, ~20k transitions | WM targets, surprise calibration | self-generated | $0, ~6 h local |
| **Bug injection** in MiniWoB (JS injected via Selenium after load): dead handler; handler bound to a neighbour; swapped label vs value; stale render; typed value echoed with truncation, case change or off-by-one; invisible overlay that intercepts clicks; clipped or overflowed text; duplicate or delayed submit; wrong navigation | paired clean/mutant transitions with exact verdict labels; also "my-mistake" pairs from deliberately wrong lookalike clicks on clean apps | labels by construction | $0, local |
| **Task/bug factory** (optional, scales best): Qwen3.8-27B writes small single-file web apps with a JS success checker; keep those the teacher can solve; mutate them with the same operators | new task semantics with programmatic reward | Apache-2.0 outputs | ~300 apps ≈ $3–5 OpenRouter |
| Rollouts during RL | outcome labels for Value; halting labels | self-generated | in RL cost |

Not used for training: Claude, GPT or Gemini outputs, and Liquid d1 outputs. Haiku and d1 stay
evaluation-only. Held-out MiniWoB tasks stay out of every stage, including the factory: reject
generated apps whose checker or text matches a held-out family.

### 2.2 Objectives (stage B, joint)

For each example, sample K ~ U{1..6} and run all iterations, with truncated backprop through the
last 3 iterations (Huginn-style). Then:

- **Deep-supervised action loss:** `Σ_k w_k · CE(z_k, a*)`, with w_k rising in k, plus the hinge
  `max(0, CE_K − CE_1 + m)` on hard-negative examples, so later iterations are pushed to beat
  iteration 1 where it is wrong.
- **Anchor:** `KL(p_1 ‖ p_1^{SFT-d})` on MiniWoB train examples. Iteration 1 keeps today's fast-path
  accuracy (81% train).
- **Plan probe:** CE on the planner text decoded from `[task, P]`. Subgoal dropout of 0.5.
- **World model:** the region-level change MSE, plus an InfoNCE that matches `Δ̂_{a}` to the
  observed change against `Δ̂` of other candidates on the same screen.
- **Value:** BCE against episode outcome, from teacher and self rollouts.
- Grounding replay and `point_2d` replay as in SFT-d, against forgetting.

Stage C adds, on the bug-injection pairs, a verdict CE with the surprise tokens as input, the
halting-controller fit, and the surprise-threshold calibration.

### 2.3 Staging

| Stage | What | Where | GPU-h | Cost |
|---|---|---|---|---|
| 0 | Layer-angle probe; untrained double-loop probe; surprise AUROC with frozen features (§3.0) | 5060 | — | $0 |
| A | Data: planner traces, hard negatives, 20k transitions, bug pairs (optional factory) | 5060 + OpenRouter | — | $0 Modal (~$8–13 OpenRouter) |
| X | **Smallest experiment** (§3): loop vs K = 1 control | H100 | 1.6 | **$7.5** |
| B | ECHO joint training: loop + plan slots + WM + value, 2,500 steps, batch 16. The workspace adds ~15% over SFT-d (~$5.5–7.5) because the context prefill dominates and W ≤ 26 | H100 | ~2.0 | ~$9.5 |
| C | Verdict head and halting controller: heads on frozen features locally; one LoRA run if needed | 5060 (+A10 1 h) | ~1 | ~$1–2 |
| D | GRPO on the 74 train tasks, factory tasks and mutated apps. Reward = success − λ·iterations − 10λ·LOOK + bug reward (§2.5). ~100 updates at $0.13–0.16 (rl-c A10 numbers; latent iterations add little rollout time) | A10 | ~10 | ~$15 |
| — | Reserve for crashes and reruns (rl-c, S2-c and rl-a all crashed once; use `modal run --detach`) | | | ~$12 |
| | **Total** | | | **~$45–47 of $55** |

If experiment X fails its go criterion, drop the loop from stage B. Train plan slots, WM verdict
and hard negatives as a K = 1 model (same cost) and move about $8 to more RL.

### 2.4 What needs more than $55

- The task/bug factory at scale (1–3k apps) plus RL over them: about $40–80 more. This is the most
  likely route from about 60% to the 70s on unseen tasks.
- Desktop and mobile environments (Android emulator or OSWorld-style VMs on Modal) for rollouts:
  $50–150. The model needs no change, only env plumbing.
- A 4B backbone (Qwen3-VL-4B): about 2.5× the cost per stage, and the 8 GB GPU would need 4-bit
  weights.
- A real-bug evaluation set: public reproducible Android bug benchmarks (as used by
  [VLM-Fuzz](https://link.springer.com/article/10.1007/s10664-026-10816-4)) for evaluation only.
  Cost is mostly engineering.

### 2.5 Bug-hunting reward (stage D, mutated apps)

- Each episode runs on either a clean app or a mutated one, 50/50; the agent doesn't know which.
- **+1** for an app-bug verdict on a mutated app whose replay reproduces and whose flagged step
  touches the mutated element.
- **−1** for a confirmed bug report on a clean app.
- **+0.05** per new (screen key, action) pair, capped per episode.
- In task mode the reward is task success, as now.
- The same policy, readouts and loop serve both modes.

---

## 3. The smallest experiment (≤ $10)

**Question.** Do extra latent iterations, each fed fresh point evidence, buy accuracy on hard steps?
Does a cheap stability rule spend them only where they help?

### 3.0 Free pre-checks (5060, before spending)

1. **Layer angles:** on 300 cached Mind2Web steps, measure the angle between consecutive layers'
   hidden states at the readout position on SFT-d. Pick the flattest 6-layer block.
2. **Untrained double loop:** run the chosen block twice at inference. A drop of 5 pp or less in
   element accuracy says the block is loop-tolerant. A collapse means picking a different block
   or 4 layers.
3. **Surprise signal:**
   - Setup: train only the region-level WM head on frozen SFT-d features, using ~5k clean MiniWoB
     transitions. Then score 1k injected-bug transitions and 1k deliberate lookalike mis-clicks.
   - Go: AUROC(bug vs clean, matched action type) ≥ 0.85.
   - Measure only: AUROC(bug vs my-mistake), with the residual alone. The loop is meant to separate
     these two.
   - This tests the bug pillar for $0.

### 3.1 Runs

Two H100 runs, identical except for K. Each is ~0.8 h, so **~$7.5** in total (cap each at 1 h with
a Modal timeout).
- **Shared:** init SFT-d merged; LoRA r16; 1,200 steps, batch 16. Data is the SFT-d mix plus
  Mind2Web train with cross-encoder top-30 hard negatives. Workspace = 4 think tokens + 2 point
  evidence + R; no WM, plan slots or controller.
- **Control:** K = 1 always. It has the same tokens and parameters, so any gain from hard negatives
  or extra tokens shows up here too.
- **Loop:** K ~ U{1..6}, deep supervision with rising w_k, and the hinge on hard negatives.

### 3.2 Evaluation (local 5060, free)

- **(a) Mind2Web, ranked candidates:** cross top-30, the same 300 steps per split as in results.md
  (900 steps). Report element accuracy and leak-adjusted step SR.
- **(b) Held-out MiniWoB:** 20 tasks × 10 seeds = 200 episodes (SE about 3.5 pp).
- **(c) K-sweep:** the loop model at K ∈ {1, 2, 4, 6, 8}, and the control at K = 1.
- **(d) Stability halting:** stop when the argmax is unchanged for 2 iterations and the margin is
  above 0.5. Report mean K and accuracy.

### 3.3 Go / no-go

| Signal | Go | No-go |
|---|---|---|
| Iterations are used: loop@K = 6 vs loop@K = 1 on (a) | ≥ +3 pp element accuracy | < +1.5 pp (flat K curve) |
| Beats the fair control: loop@K = 6 vs control on (a) and (b) | ≥ +3 pp on (a) (paired McNemar p < 0.05), or ≥ +5 pp on (b) | ≤ +1 pp on both |
| Halting spends compute where it helps | ≥ 75% of the K = 6 gain at mean K ≤ 2.5 | gain needs K ≥ 5 on most steps |

- **Go on all three:** build ECHO as specified (stage B).
- **Control gains, loop doesn't:** the hard negatives did the work. Keep them, drop the loop, and
  build the rest of ECHO at K = 1.
- **First signal fails:** latent recurrence is not worth it at 2B with this data. Spend the budget
  on planner distillation, the WM verdict and the factory instead.

---

## 4. Risks, closest prior work, and why this can beat "small VLM + text CoT"

### 4.1 Risks

1. **The loop collapses to K = 1.** In looped LMs most tokens settle at iteration 1
   ([2611.02333](https://arxiv.org/abs/2611.02333)). Settling early is fine for latency, but there
   may be nothing to gain.
   - Mitigation: each iteration receives *new* evidence (point, imagine, look), which makes the loop
     closer to iterative visual search. That has positive results on GUI grounding
     ([ReLaViS, 2610.05185](https://arxiv.org/abs/2610.05185): +3.1 pp ScreenSpot-Pro for 3.5% more
     FLOPs).
   - The hinge loss pushes later iterations to fix earlier mistakes.
   - Experiment X detects this for $7.5.
2. **The knowledge ceiling.** Looping helps knowledge *manipulation* more than knowledge capacity,
   as the Ouro authors themselves report ([2510.25741](https://arxiv.org/abs/2510.25741)). Unseen
   task semantics may need knowledge a 2B lacks. Planner distillation and the factory address that,
   not the loop. Hence the 58–65% estimate rather than 84%.
3. **Synthetic bugs may not transfer to real bugs.** Mitigations: many operator types,
   transition-level (not screen-level) judgement, mandatory replay, and an evaluation-only real-bug
   set before any claim.
4. **World-model identity shortcut and drift on real apps** (both documented in GUI WMs). We predict
   the change, use a contrastive term across candidates, and use EMA targets (LGWM-style). Surprise
   is calibrated per app on the first clean minutes of exploration (running mean and variance of
   `s_t`).
5. **Latency targets assume engineering we haven't built:** CUDA graphs or compiled inference for
   iterations, and approximate KV reuse for unchanged screen regions. Causal attention makes exact
   delta reuse impossible when the screen changes mid-sequence. §5 gives numbers with and without
   it.
6. **Plan slots drift over long episodes.** The change penalty and the probe loss bound this. Slots
   can be reset to the probe re-encoding when the probe text and the slots disagree.
7. **BPTT instability through the loop.** Truncated backprop (last 3 iterations), zero-init input
   injection, and K = 1 equal to SFT-d at init.

### 4.2 Closest prior work

- **Retrofitted recurrence into pretrained models:**
  - McLeish et al., [2511.07384](https://arxiv.org/abs/2511.07384), the
    prelude / recurrent block / coda split;
  - [2610.22075](https://arxiv.org/abs/2610.22075), the same for a VLM (TinyLLaVA), with gains on
    reasoning benchmarks;
  - [2611.33468](https://arxiv.org/abs/2611.33468), choosing the block by hidden-state angle.
  - ECHO differs: it loops only a small workspace against a cached context, not the whole sequence.
    That is what makes iterations cost one decode step.
- **Recurrent depth from scratch:** Huginn ([2502.05171](https://arxiv.org/abs/2502.05171)) and Ouro
  ([2510.25741](https://arxiv.org/abs/2510.25741)). For halting: ACT, PonderNet
  ([2107.05407](https://arxiv.org/abs/2107.05407)), and the 2026 gate critiques above.
- **Tiny recursive reasoners with deep supervision:** HRM ([2506.21734](https://arxiv.org/abs/2506.21734))
  and TRM ([2510.04871](https://arxiv.org/abs/2510.04871)). The deep-supervision recipe is borrowed
  from them.
- **Latent reasoning tokens:** Coconut ([2412.06769](https://arxiv.org/abs/2412.06769)), and the
  explicit → latent curriculum used for the plan probe.
- **Adaptive latent reasoning in agents:** ALAR ([2606.02871](https://arxiv.org/abs/2606.02871)).
  It uses latent reasoning for routine turns and escalates to CoT. ECHO has no CoT escalation; it
  only scales iterations.
- **Recurrent latent visual search:** ReLaViS ([2610.05185](https://arxiv.org/abs/2610.05185)) is the
  closest to our point and look ops.
- **GUI world models:**
  - LGWM ([2610.11942](https://arxiv.org/abs/2610.11942)): decoder-free transition verifier,
    0.987 AUC at 17 ms;
  - LWAM ([2610.14228](https://arxiv.org/abs/2610.14228)): joint latent action and transition model,
    identity shortcut;
  - MobileDreamer ([2601.04035](https://arxiv.org/abs/2601.04035)) and WebDreamer
    ([2411.06559](https://arxiv.org/abs/2411.06559)): imagination rollouts in text, which are slow.
- **Energy-based refinement:** Energy-Based Transformers ([2507.02092](https://arxiv.org/abs/2507.02092)).
  ECHO applies the idea over discrete candidates instead of gradient descent on a continuous output.
- **Latency on the critical path:** AAPT ([2607.28399](https://arxiv.org/abs/2607.28399)) shows GUI
  agents fail by being late, and that matching prepared branches beats decoding.
- **GUI testing oracles:**
  - the VLM visual-bug oracle study ([2501.09236](https://arxiv.org/abs/2501.09236));
  - GUIPilot ([2506.07385](https://arxiv.org/abs/2506.07385));
  - WebTestPilot ([2602.11724](https://arxiv.org/abs/2602.11724));
  - VLM-Fuzz ([EMSE 2026](https://link.springer.com/article/10.1007/s10664-026-10816-4)).
  None of them uses a learned transition expectation inside the acting policy.

**What I believe is new:**
- one shared workspace loop whose iterations pull evidence (point, imagine, look) under a single
  STOP/THINK/LOOK controller;
- plan slots carried across steps that can be supervised by a probe;
- a committed expectation whose residual drives halting, replanning and a typed bug verdict.

I found no prior work that combines these in a GUI agent.

### 4.3 Why this can beat "small VLM + text CoT"

1. **Measured cost.** On the 5060 a decoded token costs ~27 ms in HF and a CoT step ~140 tokens
   (~4 s). One ECHO iteration costs ~7 ms compiled (~15 ms eager), so 12 iterations cost less than
   a sentence.
2. **Measured quality.** At 2B, CoT lost to decide in every test we ran (SFT-b, SFT-d, rl-c). Its
   errors were index confusion and hallucinated state. ECHO never verbalises state. It compares
   candidates' own features and checks predicted changes against observed ones, which removes the
   path to "already checked" hallucinations.
3. **Dense credit.** Deep supervision scores the answer at every iteration. CoT SFT must imitate a
   teacher's text style token by token, which is a poor fit for 2B capacity.
4. **Bug finding comes from the same computation.** A CoT agent needs a separate expected-vs-actual
   judgement call after each action (a second slow pass). In ECHO, the expectation is a by-product
   of choosing the action, and the check is a ~5 ms vector residual.

---

## 5. Expected latency profile

Assumptions:
- batch 1, bf16;
- iterations run with CUDA graphs (~7 ms each on the 5060 and ~2 ms on the H100, memory-bandwidth
  bound: ~16 layers of weights read per iteration);
- "eager" means today's HF path, about 2× slower per iteration;
- 5060 prefill is taken from our measurements: MiniWoB decide 0.10–0.12 s; real web at ~2k tokens
  0.31–0.45 s;
- S1 keeps 1/3 of visual tokens. On real screens that is ~1.1k context tokens: ~0.20–0.26 s
  prefill on the 5060, or 0.12–0.16 s with approximate KV reuse of unchanged regions;
- H100 compiled prefill of 1.1k tokens is ~25–40 ms. Our HF-eager H100 runs were only 1.3–1.5×
  faster than the L40S because they were Python-bound, so H100 numbers assume a compiled serving
  path.

Step classes:
- **Easy:** K = 1, no LOOK.
- **Medium:** K = 3–5, point and imagine evidence.
- **Hard:** one LOOK (~200-token zoom prefill) plus K up to 12.

| Step class (share) | 5060, MiniWoB-size screen | 5060, real screen | H100, real screen |
|---|---|---|---|
| Easy (~70%) | 0.10–0.12 s | 0.20–0.26 s (0.12–0.16 with KV reuse) | 0.035–0.055 s |
| Medium (~22%) | 0.13–0.16 s | 0.23–0.30 s (0.15–0.20) | 0.045–0.07 s |
| Hard (~8%) | 0.25–0.35 s | 0.35–0.50 s (0.27–0.40) | 0.08–0.12 s |
| **Mean** | **~0.12–0.15 s** | **~0.23–0.30 s (0.15–0.21)** | **~0.045–0.065 s** |
| Expectation check after each action | +~5 ms | +~5 ms | +~1 ms |
| Bug confirmation (only on app-bug verdicts) | 3 replays × prefix length × easy-step cost, plus app reset; off the per-step budget | same | same |
| Plan-probe decode for a report (~30 tokens) | ~0.8 s, async | ~0.8 s | ~0.1 s |

Reference points:
- SFT-d decide is 0.10–0.12 s on MiniWoB and 0.3–0.45 s on Mind2Web (5060).
- The lazy 27B planner system is median 0.13 s and mean 1.4 s.
- Haiku 5.5 is 13–18 s per step.

The brief's "~0.1 s on easy steps" holds on the 5060 for MiniWoB-sized screens and for any screen on
the H100. On the 5060 with real 1–3 MP screens it needs approximate KV reuse or a tighter token
budget (about 600 context tokens). Memory on 8 GB: weights ~4.3 GB, KV for 1.5k tokens ~0.17 GB,
workspace negligible. ECHO fits with room to spare.

---

## Sources

- [Teaching Pretrained LMs to Think Deeper with Retrofitted Recurrence (2511.07384)](https://arxiv.org/abs/2511.07384)
- [Retrofitting Recurrent Vision-Language Models from Pretrained Backbones (2610.22075)](https://arxiv.org/abs/2610.22075)
- [Learning from Recurrence (2611.33468)](https://arxiv.org/abs/2611.33468)
- [Scaling Latent Reasoning via Looped Language Models / Ouro (2510.25741)](https://arxiv.org/abs/2510.25741)
- [Enabling Dynamic Computation in Looped LMs (2610.09013)](https://arxiv.org/abs/2610.09013)
- [Adaptive Depth in Looped Transformers (2607.20519)](https://arxiv.org/abs/2607.20519)
- [When Does Adaptive Halting Win? (2611.02333)](https://arxiv.org/abs/2611.02333)
- [Huginn: Scaling up test-time compute with latent reasoning (2502.05171)](https://arxiv.org/abs/2502.05171)
- [Recurrent Latent Visual Search for GUI Grounding (2610.05185)](https://arxiv.org/abs/2610.05185)
- [Adaptive Latent Agentic Reasoning (2606.02871)](https://arxiv.org/abs/2606.02871)
- [Right Screen, Wrong Transition: World Models as Verifiers for GUI Agents (2610.11942)](https://arxiv.org/abs/2610.11942)
- [Latent World Action Model for GUI Agents (2610.14228)](https://arxiv.org/abs/2610.14228)
- [MobileDreamer (2601.04035)](https://arxiv.org/abs/2601.04035)
- [Why Are GUI Agents Correct but Late? (2607.28399)](https://arxiv.org/abs/2607.28399)
- [VLM visual bug oracles (2501.09236)](https://arxiv.org/abs/2501.09236)
- [GUIPilot (2506.07385)](https://arxiv.org/abs/2506.07385)
- [WebTestPilot (2602.11724)](https://arxiv.org/abs/2602.11724)
- [VLM-Fuzz (Empirical Software Engineering, 2026)](https://link.springer.com/article/10.1007/s10664-026-10816-4)
- HRM [2506.21734](https://arxiv.org/abs/2506.21734), TRM [2510.04871](https://arxiv.org/abs/2510.04871),
  Coconut [2412.06769](https://arxiv.org/abs/2412.06769), PonderNet [2107.05407](https://arxiv.org/abs/2107.05407),
  WebDreamer [2411.06559](https://arxiv.org/abs/2411.06559), Energy-Based Transformers [2507.02092](https://arxiv.org/abs/2507.02092)
