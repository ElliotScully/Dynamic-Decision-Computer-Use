# Dynamic Decision Computer Use: Design Spec

Status: scoping draft (2026-12-01)

## 1. Goal

Build a computer-use agent that **learns at each step whether to act on a fast,
Jev-style typed decision or to escalate to slow chain-of-thought reasoning**. It
does this on a backbone whose visual input runs through a **learned screen
tokenizer** built for GUIs.

- **Now:** a research prototype that shows the hybrid works on MiniWoB++.
- **Later:** a usable agent on real web and desktop tasks.

### Background: Jev
TypeSafe AI's "System One" decision model, released 2026-09-15. It takes a state
and typed questions and returns a Choice, Score, Bool, or (since v1.14) a Box in a
single parallel pass of 70–500 ms. It produces no text. It is trained with RLCD
(RL for Calibrated Decisions). Its known limits are the reason for this project:

- It is strong on "evaluation" tasks, where the answer can be judged from the input.
- It is weak on long-horizon agent tasks (31% on ALFWorld).
- It is vulnerable to deceptive web content because it skips reasoning.

Relevant prior work:
- **InnerJev**, or first-token readout distillation: an open LLM's first-token
  distribution acts as a decision head, and distilling its post-reasoning answer
  into that readout reaches Jev-level quality in one pass.
- **Jeva**, an open System One model built from first principles.
- Cascade and judge papers that hand uncertain decisions to a stronger model.

## 2. Constraints

| Item | Value |
|---|---|
| Local GPU | RTX 5060, 8 GB VRAM, 31 GB RAM |
| Cloud | ~$100 on Modal (~25 H100-h or ~40 A100-h, check current pricing) |
| Teacher | Claude subagents running in T3 Code (see §7) |
| Stack | PyTorch, HF Transformers + PEFT, TRL (GRPO), Modal, uv |

What follows from these constraints:
- No pretraining from scratch.
- Architectural surgery plus mid-training on a ~2–4B pretrained VLM.
- QLoRA for local iteration, and Modal for the mid-training and RL runs.

## 3. Architecture

```
screenshot(s) + a11y/candidates + task
        │
        ▼
┌──────────────────────────┐
│ Learned Screen Tokenizer │  ViT patches → pruned/merged/delta UI-aware tokens
└──────────────────────────┘
        │  (far fewer visual tokens)
        ▼
┌──────────────────────────┐
│  Shared LLM backbone     │  Qwen-VL ~2–4B (LoRA + new modules)
└──────────────────────────┘
        │ hidden state h
   ┌────┴─────────────┬──────────────────┐
   ▼                  ▼                  ▼
Decide heads       Gate g(h, conf,    Reason path
(typed, 1 pass)    wm_uncert)         (CoT generation →
 • Choice  ──────► commit? ──no──►     same typed answer)
 • Box                 │yes
 • Score/Bool          ▼
                     action
        + aux: latent world model  (predict next-screen embedding | action)
```

### 3.1 Backbone
- **Default:** a Qwen-VL model of about 2–3B, such as Qwen3-VL-2B or
  Qwen2.5-VL-3B. Pick the strongest one that fits QLoRA in 8 GB, and confirm
  availability when implementation starts.
- **Alternative to evaluate:** an open GUI-specialized checkpoint (UI-TARS- or
  OS-Atlas-style), which would bring better grounding from the start.
- We keep the LLM weights, replace or augment the visual front end, and add new
  heads.

### 3.2 Learned screen tokenizer (primary tokenization target)
Screenshots dominate token cost in computer use, so the tokenizer is the main
research focus. Variants to explore, roughly cheapest first:

1. **Learned patch pruning/merging.** A light scorer over ViT patch features,
   conditioned on the task, keeps the top-k patches and merges the rest
   (ToMe-style). k can be adaptive.
2. **Temporal delta tokens.** Re-encode only regions that changed since the
   previous step, and reuse cached tokens for static regions. This should be a
   large win for multi-step episodes.
3. **Element-level pooling.** One or a few tokens per detected UI element,
   learned from a11y-tree boxes during training so that inference doesn't need
   them.
4. **Variable-length resampler.** A Perceiver-style set of queries whose count
   is predicted per screen.

Start with 1 and 2. Training uses **self-distillation**: the model on
compressed tokens must match the hidden states and outputs of the frozen model
on full tokens, with an added token-count penalty.

**Secondary tokenization ideas** (explore after v1, out of scope for the first
milestone):
- **Learned action tokens:** a VQ or FAST-style discrete vocabulary for
  click, drag, type, and coordinate patterns.
- **Dynamic text patching** in the style of BLT.

### 3.3 Decide path (Jev-style, typed by question)
- **Choice:** candidate UI elements come from the a11y tree or Set-of-Marks
  labels. A first-token readout over candidate label tokens selects the element
  and the action type.
- **Box:** a pointer head over screen tokens selects a token, then a small head
  regresses the offset inside it. This is the fallback for canvas-like UIs with
  no candidates.
- **Score/Bool:** used for sub-questions such as "is the task complete?" or
  "is this page what I expected?".
- The head must be **calibrated**. Train it with a proper scoring rule (log or
  Brier loss) against outcomes, in the spirit of RLCD.

### 3.4 Reason path
The same backbone generates chain-of-thought and then emits the **same typed
answer format**. Its post-reasoning answer distribution is distilled into the
decide readout (InnerJev-style), so the fast path keeps improving as the slow
path is used.

### 3.5 Gate / router
- **Inputs:** decide-head confidence (max probability, entropy, margin), the
  hidden state h, world-model prediction uncertainty, and step index or history
  features.
- **Output:** p(escalate).
- **Training:**
  1. Warm start with supervised labels: whether the decide path was correct at
     this step.
  2. Refine with RL, using reward = task success − λ·generated tokens −
     μ·latency.
- The decide head always runs first, so a cascade comes for free.

### 3.6 Latent world model (auxiliary)
A small predictor estimates the next screen's embedding from the current screen
tokens and the action. It is used in v1 as:
- an auxiliary loss that shapes screen tokens toward what actually changes, and
- an uncertainty signal for the gate.

Planning-time rollouts are out of scope for v1.

## 4. Training pipeline

| Stage | What | Where | Est. cost |
|---|---|---|---|
| S0 | Baselines: base model always-reason and always-decide on MiniWoB++ | local | $0 |
| S1 | Screen-tokenizer self-distillation (compressed vs. full tokens) | Modal | ~$10 |
| S2 | GUI mid-training: grounding, screenshot→a11y parsing, next-screen latent prediction (aux) | Modal | ~$25 |
| S3 | SFT: reason path on teacher CoT traces; decide heads on actions | Modal/local | ~$15 |
| S4 | Reasoning→readout self-distillation (InnerJev) + calibration | local/Modal | ~$5 |
| S5 | Gate: supervised warm start → GRPO in MiniWoB++ with compute penalty | Modal | ~$20 |
| — | Reserve for reruns | — | ~$25 |
| S6 (later) | RL for token efficiency; move to WebArena-lite / OSWorld subsets | later budget | — |

### Data
- **Public datasets:** MiniWoB++ demonstrations, Mind2Web, AndroidControl, and
  GUI grounding sets such as ScreenSpot-style data.
- **Teacher traces:** step-level CoT plus action, generated by Claude subagents
  from a screenshot, the a11y tree, and the task.
- **Self-generated rollouts:** from the agent during RL.

## 5. Environment
- **v1:** MiniWoB++. It is cheap, fast, and has programmatic rewards. It mixes
  "evaluation" tasks, where the decide path should win, with multi-step tasks
  that need reasoning, which makes it a good routing testbed.
- **Later:** WebArena-lite, then OSWorld subsets. Eventually a Fedora desktop
  environment for the usable agent.

## 6. Success criteria for milestone 1 (all four)
1. **Beats both baselines:** higher task success than always-decide and
   always-reason.
2. **Pareto win on compute:** at least always-reason success, with far fewer
   generated tokens and lower latency.
3. **Screen-token reduction:** at least 3x fewer visual tokens per step, with
   at most ~1–2 points of success lost compared with full tokens.
4. **Calibration:** low ECE for the decide head, and escalations that really
   are concentrated on steps the decide path gets wrong.

**Required ablations:**
- random gate
- fixed confidence-threshold gate, with no learning
- no world-model auxiliary loss
- full vs. compressed screen tokens
- no reasoning→readout distillation

## 7. Teacher via Claude subagents
- Subagents read screenshot files and a11y dumps and write JSONL traces
  containing reasoning, a typed action, and confidence. They are driven by a
  batch script that writes prompts and screenshots to disk.
- **Throughput** is limited by subscription rate limits. Budget for a few
  thousand step-level traces and prioritize hard, multi-step tasks.
- **Check first:** Anthropic's terms restrict using outputs to train competing
  models. Confirm that this research use is allowed under your plan. If it isn't,
  or if volume runs out, fall back to an open-weight teacher on Modal.

## 8. Risks
- **Visual front-end surgery** can break the pretrained vision–language
  alignment. Mitigation: S1 distillation against the frozen full-token model,
  plus LoRA on the LLM.
- **8 GB VRAM:** local runs are for debugging and small QLoRA jobs only. Every
  real run goes to Modal.
- **Sparse RL reward:** warm-start the gate with supervised labels, and use
  MiniWoB's dense, fast episodes.
- **Deceptive-content vulnerability** on the fast path (see "Too Fast to
  Doubt?"). Add adversarial MiniWoB variants and check that the gate escalates
  on them.

## 9. Open questions
- [ ] Exact backbone: Qwen3-VL-2B or Qwen2.5-VL-3B, or a GUI-specialized
      checkpoint. Benchmark zero-shot on MiniWoB++ in S0.
- [ ] Choice candidate source at inference: a11y tree only, or learned
      Set-of-Marks for non-a11y apps.
- [ ] Gate granularity: per step only, or also mid-reasoning early exit (stop
      CoT once the readout is confident).
- [ ] Compute-penalty schedule λ, μ, and whether to expose a user-set "budget
      knob" at inference.
- [ ] Which tokenizer variant (§3.2) wins, and whether variants can be stacked.
- [ ] When to start the action-token tokenization branch.

## 10. Next steps
1. Set up the repo: uv project, Modal app skeleton, MiniWoB++ harness.
2. S0 baselines with the candidate backbones.
3. Build the teacher-trace generation script for Claude subagents.
4. Prototype screen-tokenizer variant 1 (pruning/merging) and run S1.
