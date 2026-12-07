# Results log

MiniWoB++ v1 suite (25 tasks), held-out eval seeds 1000+. "10-seed" = 250 episodes.
Success = miniwob raw reward 1.0. Backbone: Qwen3-VL-2B-Instruct, bf16.

## Baselines (zero-shot, 3 seeds, prompt with action history)

| Policy | Success | Eval tasks | Multi-step | Tokens/ep | Latency/ep |
|---|---|---|---|---|---|
| Random | 28% | 44% | 11% | 0 | 0 |
| Decide | 52% | 82% | 19% | 0 | 0.3 s |
| Reason | 67% | 97% | 33% | 352 | 9.8 s |

## Teacher bake-off (12 hard tasks)

GPT-6.2 Sol (high, via Codex) 10/12; Qwen3.8-27B (high, OpenRouter) 30/36; MiMo-V2.6-Pro
30/36. All failed only the two tasks the action space couldn't do at the time. Same step
counts on matched seeds. Chosen teacher: **Qwen3.8-27B** (Apache-2.0, ~$0.0005/step).
Claude/Gemini/OpenAI subscription outputs were not used for training (terms).

## S3 SFT (sft-a: 1162 teacher + 464 self steps, 300 steps LoRA r16)

| Policy (10-seed) | Success | Eval | Multi | Tokens/ep | Latency/ep | Escalated |
|---|---|---|---|---|---|---|
| Decide | 86.0% | 94.6% | 76.7% | 0 | 0.16 s | 0 |
| Cascade (local reason, conf<0.9) | 85.2% | 96.9% | 72.5% | 28 | 0.92 s | 22% |
| Reason | 86.8% | 98.5% | 74.2% | 136 | 3.65 s | 100% |
| Decide + S1 tokenizer (keep 1/3) | 82.8% | 92.3% | 72.5% | 0 | 0.18 s | 0 |
| **Decide → remote Qwen3.8-27B (conf<0.9)** | **95.2%** | 96.9% | **93.3%** | 80 | 0.99 s | 24% |

## S4 calibration / gate (612 held-out states, step level)

Decide is already calibrated (ECE 0.020 → 0.011 with T=1.05). Step accuracy: decide 93.3%,
local reason 90.2%, oracle router 95.1% at 2% escalation. Confidence detects decide errors
well (AUROC 0.88), but local reasoning is usually wrong on the same steps, so routing to it
gains ≤ +0.5 pts. The learned gate ties raw confidence. **Bottleneck: the slow path's
quality, not the router** → escalate to a stronger model, and improve reasoning (S2, RL).

Failure analysis of local reasoning: index confusion (checkbox [0] vs its label [1]),
hallucinated state ("already checked"), multiple answers in one line.

## S1 screen tokenizer

Keep 43/130 visual tokens. Base model: 93.8% label agreement after 300 steps (random
pruning 81%). On the SFT model (2000 steps): 95–96% agreement, KL 0.08. End-to-end decide
success −3.2 pts vs full tokens → train SFT on compressed inputs next.

## S2 GUI mid-training (2000 steps, A100-80GB, ~0.7 s/step)

Grounding point accuracy 1% → 72%; screen parsing token accuracy 70% → 94%; world model
MSE 0.66 vs 1.14 for copy-current-screen.

## S3 SFT-b (on S2 base; 1301 teacher + 464 self steps incl. enter-text-2/social-media)

| Policy (10-seed) | Success | Eval | Multi | Tokens/ep | Latency/ep | Escalated |
|---|---|---|---|---|---|---|
| Decide | 94.8% | 96.9% | 92.5% | 0 | 0.19 s | 0 |
| **Decide → remote Qwen3.8-27B (conf<0.9)** | **96.0%** | 97.7% | 94.2% | 42 | 0.53 s | 13% |
| Local reason | 88.8% | 96.9% | 80.0% | 140 | 4.18 s | 100% |

S2 mid-training + more data: decide +8.8 pts (multi-step +15.8). Local reasoning still hurts;
remote escalation still helps and is needed less as the local model improves (24% → 13%).

## v2: action space + 94-task suite (74 train / 20 held-out tasks)

Key presses + drag added (PROMPT_VERSION 2). Teacher (Qwen3.8-27B) on 68 replayable train
tasks: 1088/1479 episodes succeed (73.6%; evaluation 95%, multistep 72%, keyboard 68%,
drag 58%), $1.83. Teacher fails on ascending-numbers, find-greatest, form-sequence-2,
order-food (0/25). Training set for SFT-c: 3403 steps, held-out tasks excluded (note:
sft-a/b trained on some tasks that are now held out — only SFT-c onward is clean).

## Held-out tasks (20 tasks never in SFT-c/S2-b/RL training, 5 seeds)

| Model / policy | Held-out success |
|---|---|
| Base zero-shot decide | 31% |
| sft-b decide (trained on 8 of these tasks — contaminated) | 53% |
| sft-b → remote 27B | 66% |
| **SFT-c decide (clean)** | **48%** |
| SFT-c decide, compressed 43/130 tokens | 48% |
| SFT-c → remote 27B (50% escalated) | 64% |

## SFT-c (S2-b base, 3403 v2 steps, compression-aware p=0.5)

74 training tasks × 3 seeds: decide 78.8% (teacher on the same tasks: 73.6%), compressed
76.1%. Val decide acc 92.0% full / 92.3% compressed. Compression gap: −2.7 pts on train,
0 on held-out (was −3.2 before compression-aware training). The student has reached the
teacher, so further gains need RL.

## S5 RL (rl-a: from SFT-c, 20 partial-success train tasks, 8 groups × 8 episodes/update)

Rollout success 44% (updates 1–10) → 60% (41–49); run stopped at update 49 (local client
timeout; use `modal run --detach` for long jobs). Router stayed at p(reason)≈0.1 (local
reasoning gives no reward signal).

| 20 RL tasks × 5 seeds | Success | Steps/ep |
|---|---|---|
| SFT-c decide | 56% | 3.39 |
| **rl-a update 45** | **62%** | 3.33 |

6 tasks improved (copy-paste 3→5/5, choose-date-medium, form-sequence(-2), drag-items), none
worse. Held-out (20 unseen tasks): 48% → 48%, no generalization loss. Next: rl-b over all 74
training tasks from the merged rl-a model.

## RL rl-b (from merged rl-a, all 74 train tasks)

At update 60: train 78.8% (SFT-c) → **80.2%** (fewer steps: 2.94/ep), held-out 48% → 47%
(noise). The router learned to stop reasoning locally (p(reason) 0.09 → 0.007) from reward
and token cost alone — consistent with the offline S4 finding. MiniWoB gains are saturating;
next lever for generality is real-world data (Multimodal-Mind2Web, real-screen grounding).

## Costs so far

Modal ≈ $20 (S1, S2-a, S2-b, SFT a/b/c, gate labelling); OpenRouter ≈ $3 (bake-off,
~3.3k teacher episodes, remote-escalation evals).

## Mind2Web offline benchmark (decide, 100 steps per split, ~30 candidates incl. the positive)

Real-website steps from Multimodal-Mind2Web, cropped to 1280x960 (972 visual tokens at the
1024-token cap, ~2050 input tokens). Conversion and metric approximations:
`ddcu.data.mind2web`, `ddcu.eval.mind2web`. Base zero-shot answers "done" on 37% of steps.

| Model | test_task ele / opF1 / step SR | test_website | test_domain |
|---|---|---|---|
| Base zero-shot | 24% / 0.46 / 18% | 15% / 0.46 / 13% | 13% / 0.51 / 13% |
| SFT-c (MiniWoB only) | 47% / 0.80 / 40% | 34% / 0.75 / 29% | 41% / 0.93 / 40% |

## ScreenSpot-v2 (real screens, 300-example random subset, seed 0)

Zero-shot transfer of the S2-b Box head (trained on MiniWoB 160×210 only) to 1–3 MP
screenshots. A hit is a predicted point inside the gt bbox. `scripts/eval_screenspot.py`,
results in `runs/screenspot/`.

| Model / method | Visual tokens (mean) | All | Mobile text | Mobile icon | Desktop text | Desktop icon | Web text | Web icon |
|---|---|---|---|---|---|---|---|---|
| S2-b Box head, cap 1024 | 948 | 36.3% | 53.8% | 40.7% | 45.7% | 27.6% | 25.8% | 21.6% |
| **S2-b Box head, cap 2048** | 1803 | **41.3%** | 61.5% | 40.7% | 42.9% | 27.6% | 31.8% | 35.3% |
| S2-b Box head, cap 4096 | 2717 | 38.0% | 58.5% | 35.2% | 40.0% | 24.1% | 28.8% | 33.3% |
| Base model, text `point_2d` (reference) | 1803 | 85.3% | 95.4% | 72.2% | 91.4% | 82.8% | 89.4% | 78.4% |

n = 119 mobile (65 text / 54 icon), 64 desktop (35 / 29), 117 web (66 / 51).
The Box head reaches 80% on MiniWoB val but 41% on real screens. It is best at 2048
tokens, and at 4096 tokens it is further from the MiniWoB training resolution.
Qwen3-VL-2B's own coordinate output is far stronger (85%). Its GUI grounding pretraining
is not reaching the Box head, which is trained from scratch on MiniWoB. Next: train S2
with the OS-Atlas real-screen data (`--real-dir data/grounding/osatlas
--mix-real-grounding 0.3 --max-visual-tokens 2048`, see training.md). Also consider
initializing or distilling the pointer from the model's text coordinates.

ScreenSpot v1 (300-example subset, cap 2048): S2-b Box head 44.7% (mobile 50%, desktop
40%, web 42%) — the same picture as v2.

Text grounding after SFT: SFT-c and rl-a score **0%** on ScreenSpot-v2 text `point_2d`
(base 85%); they answer with words ("cloudy"), not coordinates. Choice-only SFT erased the
native grounding skill. Fix for SFT-d: mix in OS-Atlas `point_2d` replay as "text" SFT
examples (`scripts/prepare_replay.py`, `--source-weights`).

## Modal GPU choice (SFT-d workload: batch 16, ~2k tokens/example, grad checkpointing, 16 GB peak)

| GPU | $/h (+8 CPUs) | s/step | 2500-step SFT run |
|---|---|---|---|
| **H100** | 4.67 | 2.3 | **1.6 h, ~$7.5** |
| A100-80GB | 3.07 | 4.3 | 3.0 h, ~$9.2 |
| L40S | 2.37 | 7.4 | 5.2 h, ~$12.3 |

H100 is both fastest and cheapest per run, so it is now `DEFAULT_GPU`. Several small GPUs
would not help: single-GPU code, and L4/T4 cost about the same per FLOP as the L40S.

S2-c (OS-Atlas real grounding mixed in, step 1500): ScreenSpot-v2 Box head **76.3%**
(S2-b 41.3%): mobile 86.6%, desktop 71.9%, web 68.4%. Run crashed at step 1610 (cause not
visible); real-screen val accuracy had peaked at step 1250 (74.5%).

## SFT-d (S2-c base; MiniWoB v2 traces + Mind2Web train + OS-Atlas point_2d replay, H100, 2500 steps, ~$5.5)

| Eval | SFT-c | **SFT-d** |
|---|---|---|
| ScreenSpot-v2 text `point_2d` (300 subset, 2048 tok) | 0% | **86.3%** (base 85.3%, UI-TARS-2B 84.7% published) |
| Mind2Web step SR task / website / domain | 40 / 29 / 40% | **73 / 67 / 74%** (now trained on Mind2Web train) |
| MiniWoB 74 train tasks × 3 (decide) | 78.8% | **81.1%** (rl-b 80.2%) |
| MiniWoB 20 held-out × 5 (decide) | 48% | 46% |
| held-out, compressed 1/3 tokens | 48% | 49% |

Grounding replay fixed the forgetting and slightly beats the base (mobile 89%, desktop 84%,
web 85%; text 93%, icon 78%). Mind2Web decide latency ≈ 0.4 s/step at ~2050 input tokens
on the RTX 5060. Held-out MiniWoB is flat across SFT-c → rl-b → SFT-d (46–49%): more
in-distribution data does not transfer to unseen MiniWoB tasks.

RL GPU check (rl-c settings, 3 updates on H100 vs rl-c's first 23 on L40S): H100 rollouts
≈1.3–1.5× faster at matched tokens/episode (e.g. 58 tok/ep: 179 s vs ~230–280 s) and the
update step is no faster (~35–64 s on both: small batches, Python-bound). At 2× the hourly
price, the H100 costs more per RL update, so RL stays on the L40S (`RL_GPU`).

## Same-hardware comparison vs UI-TARS-2B, and screenshot-only Mind2Web

All runs use the local RTX 5060 (8 GB), HF transformers `generate` (greedy), sdpa, bf16,
and batch 1. Results are in `runs/compare/`.

### ScreenSpot-v2, the same 300 examples (seed 0)

Latency is the wall-clock time of the model call alone: prefill plus decode for text, the
single forward pass for the Box head. It is measured with CUDA sync, after 3 warmup calls.
Image preprocessing and host-to-device copies are not included. The cap is 2048 visual
tokens for every model. The cap fit in 8 GB for all of them, so no lower cap was needed.

| Model / output | Visual tok | All | Mob text | Mob icon | Desk text | Desk icon | Web text | Web icon | Latency mean / median (s) | Gen tokens |
|---|---|---|---|---|---|---|---|---|---|---|
| UI-TARS-2B-SFT, official grounding prompt | 1839 | 81.3% | 98.5 | 75.9 | 82.9 | 65.5 | 81.8 | 72.5 | 1.07 / 1.15 | 11.8 |
| UI-TARS-2B-SFT, own default cap (2700 tok) | 2383 | 82.0% | 96.9 | 72.2 | 85.7 | 65.5 | 83.3 | 78.4 | 1.45 / 1.59 | 11.8 |
| Base Qwen3-VL-2B, text `point_2d` | 1803 | 85.3% | 95.4 | 72.2 | 91.4 | 82.8 | 89.4 | 78.4 | 1.23 / 1.27 | 27.1 |
| **SFT-d, text `point_2d`** | 1803 | **86.3%** | 96.9 | 79.6 | 94.3 | 72.4 | 89.4 | 78.4 | 0.94 / 1.00 | 16.8 |
| S2-c Box head (one pass), LoRA merged | 1803 | 77.0% | 93.8 | 79.6 | 82.9 | 65.5 | 74.2 | 58.8 | **0.54 / 0.60** | 0 |
| S2-c Box head, LoRA unmerged (peft) | 1803 | 76.3% | 92.3 | 79.6 | 77.1 | 65.5 | 74.2 | 60.8 | 0.79 / 0.71 | 0 |

- **UI-TARS setup.** The prompt is `"Output only the coordinate of one point in your
  response. What element matches the following task: " + instruction`, from
  github.com/bytedance/UI-TARS README_v1.md. The model answers `(x,y)` in 0-1000 relative
  coordinates. The license is Apache-2.0. The official example uses vLLM with
  `frequency_penalty=1`, but we ran plain greedy decoding. On the full 1272 examples UI-TARS
  publishes 84.7%, against our 82.0% on this subset (n = 300, SE ≈ 2.2 pp).
- **Visual tokens.** "Same cap" means the same number of merged tokens. A UI-TARS token is
  28×28 px (Qwen2-VL) and a Qwen3-VL token is 32×32 px. At 2048 tokens, UI-TARS therefore
  sees about 22% fewer pixels.
- **Paired tests (McNemar, same 300 examples).**
  - SFT-d vs UI-TARS at 2048 tokens: 33 vs 18 discordant examples, p = 0.05.
  - SFT-d vs UI-TARS at 2700 tokens: 29 vs 16, p = 0.07.
  - SFT-d vs base: p = 0.70, so no difference.
- **Latency breakdown (SFT-d, 50 examples).** A single prefill forward takes 0.51 s and
  each decoded token about 27 ms in HF generate.
  - The one-pass Box head costs one prefill (0.54 s). That is 1.7× faster than SFT-d text
    and 2.0× faster than UI-TARS, but it is 9 pp less accurate.
  - SFT-d's text output is faster than UI-TARS's (0.94 vs 1.07 s) even though it emits more
    tokens (16.8 vs 11.8). UI-TARS uses more pixels per token budget and has a slower
    prefill.
  - None of this is a vLLM or serving benchmark.

### Multimodal-Mind2Web, screenshot-only (SeeClick-style) protocol

`scripts/eval_mind2web.py --protocol screenshot --data-root data/mind2web/full`. The data
is all three test splits, prepared with `prepare_mind2web.py --shards 99 --limit 0 --root
data/mind2web/full`.

**What the model gets.** It sees only the screenshot, the task, and the last 4
ground-truth action reprs. It answers `{"action", "point_2d", "value"}`. It gets no
candidates and no value options.

**Scoring** (`ddcu.eval.mind2web`):
- Element accuracy: the point falls inside the gold box.
- Op F1: token F1 of `CLICK` / `TYPE v` / `SELECT v`, with the value lowercased and HOVER
  and ENTER counted as CLICK, as in SeeClick's `mind2web_test.py`.
- Step SR: element correct and op F1 = 1.

We chose this protocol because every published ~2B GUI model reports it: UI-TARS-2B,
ShowUI-2B and Qwen2-VL-2B. MindAct's top-50 ranker-candidate protocol only has numbers for
HTML-only Flan-T5 models.

| Model | n steps (tasks) | test_task ele / opF1 / SR | test_website | test_domain | Latency mean (s) | Gen tok |
|---|---|---|---|---|---|---|
| SFT-d, full splits (micro) | 1256 (177) / 973 (142) / 3826 (694) | 41.2 / 65.2 / 27.3 | 43.5 / 61.9 / 27.3 | 43.7 / 65.2 / 30.2 | 0.95 / 0.93 / 1.06 | 26 |
| SFT-d, full splits (macro over tasks) | same | 44.0 / 68.5 / 30.5 | 46.6 / 63.7 / 30.6 | 45.4 / 69.4 / 33.1 | | |
| Base Qwen3-VL-2B, first 300 steps/split | 300 ×3 | 36.7 / 58.8 / 22.7 | 36.0 / 52.3 / 18.7 | 36.3 / 55.3 / 21.0 | 1.15 / 1.15 / 1.40 | 35 |
| SFT-d, the same 300 steps/split | 300 ×3 | 43.7 / 69.2 / 32.0 | 43.7 / 61.2 / 26.7 | 43.3 / 65.5 / 30.3 | 0.98 / 0.93 / 1.16 | 26 |

Published screenshot-only numbers (ele / op F1 / step SR):

| Model | test_task | test_website | test_domain | Source |
|---|---|---|---|---|
| UI-TARS-2B | 62.3 / 90.0 / 56.3 | 58.5 / 87.2 / 50.8 | 58.8 / 89.6 / 52.3 | arxiv.org/abs/2501.12326 (Tab. 7); HF model card |
| ShowUI-2B (fine-tuned) | 39.9 / 88.6 / 37.2 | 41.6 / 83.5 / 35.1 | 39.4 / 86.8 / 35.2 | arxiv.org/abs/2411.17465 (Tab. 4) |
| ShowUI-2B zero-shot | 21.4 / 85.2 / 18.6 | 21.9 / 81.9 / 16.8 | 24.4 / 83.9 / 21.4 | same |
| Qwen2-VL-2B (fine-tuned) | 37.7 / 86.4 / 33.2 | 36.0 / 79.2 / 27.6 | 36.3 / 81.8 / 30.7 | same |
| SeeClick-9.6B | 28.3 / 87.0 / 25.5 | 21.4 / 80.6 / 16.4 | 23.2 / 84.8 / 20.8 | arxiv.org/abs/2401.10935 (Tab. 4) |
| TongUI-3B (Qwen2.5-VL-3B) | 53.4 / 89.0 / 48.8 | 54.2 / 86.4 / 48.1 | 53.8 / 88.2 / 49.5 | arxiv.org/abs/2504.12679 (Tab. 6) |
| Qwen2.5-VL-3B zero-shot (as reported by TongUI) | 2.5 / 14.5 / 0.4 | 2.7 / 12.6 / 1.0 | 3.3 / 24.2 / 1.7 | same |

For reference, MindAct with top-50 candidates and HTML only gets 52.0 / 38.9 / 39.6 step SR
with Flan-T5-XL (3B) (arxiv.org/abs/2306.06070, Tab. 2).

**Reading.**
- SFT-d's element accuracy (41-44%) is about ShowUI-2B level and well below UI-TARS-2B
  (58-62%).
- SFT-d's step SR (27-30%) is below both, because of its op F1. SFT-d never trained on this
  generative action format. On test_task and test_website it calls 24-29% of CLICK steps "SELECT" and often leaves out
  TYPE/SELECT values. On SELECT steps its step SR is 4-9%.
- The decide readout's 73/67/74% (earlier section) is **not** comparable. In that setup the
  positive element and the typed values are always offered as choices.
- The claim "roughly equal to the best ~2B models" holds for ScreenSpot grounding. It does
  not hold yet for Mind2Web agent steps: UI-TARS-2B leads by about 25 pp step SR.

**Protocol differences that remain.**
- Data and screenshots:
  - Our data is the human-verified Multimodal-Mind2Web test splits. SeeClick and ShowUI
    use SeeClick's own parse of raw Mind2Web, so their n differs. UI-TARS does not state
    its exact setup.
  - Our screenshots are 1280×960 crops at a random offset that always contains the target
    (`ddcu.data.mind2web`). SeeClick uses 1920×1080 random crops around the target.
  - 363 of 6418 steps are skipped (6%): the positive has no box, or it lies outside the
    screenshot. SeeClick also drops steps without a bbox.
- Prompt and model input:
  - History is Mind2Web's own action reprs (`[link] X -> CLICK`). SeeClick instead
    re-serializes the past 4 actions in its click-point format.
  - The prompt is ours, zero-shot for this format. The published models are fine-tuned on
    Mind2Web train in exactly this format. SFT-d saw Mind2Web train only in the
    candidate-choice format.
  - The cap is 2048 tokens, so the 1280×960 crop is shown at native size (1200 tokens).
- Metrics:
  - Op F1 follows SeeClick: lowercased values, compared at the action-type level. MindAct
    is case-sensitive.
  - We report micro and task-macro averages. Papers rarely say which one they use.

Cost: about 1.7 h of local GPU for the Mind2Web runs and about 0.5 h for ScreenSpot.

## rl-c: RL with forced reasoning (min p(reason) 0.3, from SFT-d, L40S)

Crashed at update 39 (chromedriver failed to start in the container); evaluated update 30.
The router still drove its own p(reason) from 0.09 to 0.003, and train-task rollout
success did not rise (0.78 → 0.75). Held-out (20 unseen tasks × 5 seeds):

| Policy | SFT-d | rl-c update 30 |
|---|---|---|
| Always decide | 46% | 47% |
| Always reason | 45% | 43% |

Negative result: at 2B, the local reasoning path does not beat decide even on unseen
tasks, and RL on it does not change that. Keep decide locally; the slow path is remote
escalation (SFT-c → 27B: 48% → 64% held-out).

RL GPU sweep (3 updates each, rl-c settings; GPU + 8 CPUs priced): per update at ~50–60
generated tokens/episode, A10 ≈ 360 s ≈ $0.13, L40S ≈ 300 s ≈ $0.20, L4 ≈ 520 s ≈ $0.16,
H100 ≈ 240 s ≈ $0.31. Peak GPU memory 4.4–5.1 GB. `RL_GPU` is now the A10 (cheapest; ~1.2×
slower than the L40S).

## Cloud models on MiniWoB held-out (same observation, choices and action space as ours)

| Policy | Held-out ×5 (100 ep) | Same 38 ep (19 replayable tasks × seeds 1000–1001) | Train ×1 | Step latency mean | Cost / 100 ep |
|---|---|---|---|---|---|
| Liquid d1.3-ultra (every step, OpenRouter decisions API) | **67%** | 26/38 (68%) | 81% | 0.29 s | ~$0.009 |
| Liquid d1.2-ultra | 67% | — | — | 0.26 s | ~$0.009 |
| Claude Haiku 5.5 (T3 sub-agent, one short reasoning line per step) | — | **32/38 (84%)** | — | ~13–18 s incl. agent overhead | subscription |
| SFT-d decide (local, RTX 5060) | 46% | 19/38 (50%) | 81% (×3) | 0.12 s | $0 |
| SFT-c → Qwen3.8-27B at conf<0.9 | 64% | — | — | 1.31 s | ~$0.30 |

d1 sees our 160×210 screenshot natively (~53 image tokens) plus the same element list and
lettered choices. Haiku's 6 failures: book-flight ×2 (one stalled on "replay diverged"),
daily-calendar ×2, a partial click-checkboxes-soft, and `done` instead of Submit on
drag-shapes; it also skipped viewing some screenshots. Haiku latency is agent wall time,
not comparable to model latency. Evaluation only; none of these outputs are training data.
Where d1 beats SFT-d most: copy-paste-2, social-media, click-checkboxes-soft, click-shades.

## Mind2Web with ranked candidates (full pages, no oracle positive)

The decide eval above offers ~30 candidates that always include the positive. Real pages
have hundreds of elements, so a ranker now narrows them first (`ddcu.data.rank`,
`scripts/rank_mind2web.py`, `scripts/eval_mind2web.py --candidates ranked`).

**Rankers.** Each one scores every Mind2Web candidate of the page (pos + neg candidates with a
box) against the task plus the last 2 action reprs.
- `bm25`: Okapi BM25 over the page's own elements (role, text, aria/title/alt/value/name/id/class).
- `embed`: BAAI/bge-small-en-v1.5 (MIT, 33M) cosine similarity, zero-shot.
- `cross`: cross-encoder/ms-marco-MiniLM-L6-v2 (Apache-2.0, 23M), fine-tuned on all 27
  Mind2Web train shards (`scripts/train_ranker.py`: listwise loss, 1 positive + 31
  negatives with half from BM25's top 50, 3 epochs, ~18 min on the RTX 5060). Held-out
  train tasks: recall@50 93.5%. Saved in `checkpoints/ranker/minilm-m2w`.
- An RRF hybrid of bm25 and embed was worse than bm25 alone on a 300-step check, so it was dropped.

### Recall of a positive in the top k (all prepared test steps: 1256 / 973 / 3826)

"page" ranks the whole page (MindAct's setting; 587 / 601 / 475 elements on average).
"window" ranks only the elements shown in the step's 1280×960 crop (152 / 142 / 130),
which is what the decide prompt can show. Latency is one `rank()` call on the RTX 5060
(tokenize, score and sort; HTML parsing not included), mean over steps.

| Ranker / pool | test_task @10/20/30/50 | test_website | test_domain | Latency mean (ms) |
|---|---|---|---|---|
| bm25 / page | 19 / 33 / 44 / 56 | 22 / 35 / 45 / 59 | 26 / 39 / 49 / 62 | 5–7 |
| embed / page | 11 / 17 / 22 / 30 | 13 / 19 / 23 / 31 | 14 / 22 / 28 / 37 | 73–93 |
| **cross / page** | 74 / 83 / 88 / **92** | 57 / 67 / 74 / **81** | 60 / 73 / 79 / **86** | 95–128 |
| bm25 / window | 33 / 51 / 65 / 82 | 39 / 56 / 71 / 86 | 43 / 64 / 76 / 88 | 1.5–1.9 |
| embed / window | 18 / 32 / 43 / 60 | 22 / 33 / 44 / 62 | 26 / 41 / 53 / 70 | 26–32 |
| **cross / window** | 82 / 91 / **94** / 97 | 69 / 81 / **89** / 93 | 74 / 87 / **92** / 95 | 26–33 |

MindAct's DeBERTa-base (86M) candidate generator reports 88.9 / 85.3 / 85.7% recall@50 on
cross-task / cross-website / cross-domain (arxiv.org/abs/2306.06070, results
section, "Candidate Generation" paragraph). Our 23M MiniLM lands at 91.6 / 81.2 / 86.4% on the full page. Our step sets
differ from MindAct's: these are the Multimodal-Mind2Web steps that `prepare_mind2web.py`
keeps, 6% are dropped. The zero-shot embedding model is far below BM25 here. Page elements
are short and the task describes the goal, not the element, so the model needs to be trained
on this data (like MindAct's ranker).

### End-to-end: SFT-d decide on ranked candidates (first 300 steps per split of data/mind2web/full)

Same steps for every row. The top k of the window pool (cross or bm25) are shown in a seeded
random order, like the oracle candidates. Any Mind2Web positive counts as the right element.
Wrappers and duplicates around the positive stay in, and only input-like tags get TYPE choices.
"offered" is the share of steps whose positive is among the k.

| Candidates | offered (task / web / dom) | test_task ele / opF1 / SR | test_website | test_domain | decide input tok |
|---|---|---|---|---|---|
| Oracle ~30 (positive always offered) | 100 / 100 / 100 | 78.3 / 0.93 / 76.7 | 72.0 / 0.90 / 69.7 | 76.0 / 0.93 / 71.3 | 2070 |
| cross top-10 | 81 / 68 / 69 | 56.0 / 0.89 / 53.7 | 45.0 / 0.86 / 42.7 | 49.7 / 0.87 / 47.0 | 1410 |
| cross top-20 | 91 / 79 / 84 | 61.0 / 0.89 / 59.3 | 49.7 / 0.86 / 47.3 | 53.0 / 0.87 / 49.3 | 1710 |
| **cross top-30 (default)** | 94 / 90 / 89 | 61.3 / 0.92 / **59.0** | 51.7 / 0.88 / **50.3** | 53.3 / 0.86 / **49.3** | 2000 |
| cross top-50 | 97 / 94 / 96 | 59.3 / 0.90 / 57.3 | 51.7 / 0.88 / 50.3 | 51.0 / 0.87 / 47.7 | 2600 |
| bm25 top-30 | 69 / 65 / 78 | 50.3 / 0.92 / 49.3 | 40.7 / 0.87 / 39.3 | 51.0 / 0.89 / 46.3 | 2140 |
| Screenshot-only (same 300 steps, section above) | – | 43.7 / 0.69 / 32.0 | 43.7 / 0.61 / 26.7 | 43.3 / 0.66 / 30.3 | – |

On these 300 steps the oracle scores 77/70/71, close to the earlier 73/67/74 on a different
100-step subset. Ranked candidates cost 18–22 pp of step SR, which leaves 59/50/49%. That
is still well above the screenshot-only 32/27/30.

**Where the loss comes from.**
- Recall explains only part of it: cross top-30 misses the positive on 6–11% of steps.
- Ranker-chosen distractors cause the rest. On steps where the oracle run is right and the
  positive is offered, ranked-mode element accuracy is only 73–77%. Of the wrong picks on
  test_task, 87 of 99 are a different, task-relevant element, such as "Last Name" for
  "First Name", or the "Used" label when the step wants the year select. Only 12 are
  wrappers or duplicates with the same text.
- The oracle's random window negatives are easy, so the oracle number overstates decide
  accuracy, not just recall. Training SFT on ranker-picked hard negatives is the obvious next step.
- k = 30 is the default: top-50 adds recall but loses step SR, and top-20 is within 0–3 pp
  at 15% fewer tokens.

**Latency per step.** The cross ranker on the window takes 25–35 ms (95–130 ms on the full
page). The decide readout takes 0.31–0.45 s, scaling with k. One cross top-50 test_domain
run averaged 2.0 s, probably GPU contention; the other decide latencies are 0.3–0.6 s. So
ranking adds under 10% to a step.

**Caveats.**
- *Gold-value leak in this candidate eval (pending fix).* `_text_options` in
  `ddcu.data.mind2web` adds the gold TYPE/SELECT value and values from later steps of the
  task to the typing choices. Op F1 and step SR on TYPE/SELECT steps are therefore
  optimistic for every candidate-protocol row: the oracle, all ranked rows, and the earlier
  Mind2Web decide tables. TYPE/SELECT steps make up 41 / 59 / 57 of the 300 steps here
  (their SR is reported separately in `runs/mind2web/ranked/*/<split>.jsonl`, by `op`).
  Element accuracy and click-step SR are unaffected by this leak. The screenshot-only
  protocol has no text options, so it is unaffected.
- *Target-centered crop.* The 1280×960 crop is placed around the target (`_window`). This
  favors every candidate-protocol number and the screenshot-only one. It also defines the
  "window" pool, so window recall is optimistic. Page-pool recall does not use the crop.
- Only input-like tags are editable in ranked mode. TYPE/SELECT steps whose positive is a
  `<label>`, `<li>` or similar can't be solved: 1 / 7 / 5 of the 300 steps.
- The recall table and the model selection used test data only for ranker choices (history
  length, and dropping the hybrid). The cross-encoder's epochs were chosen on held-out train
  tasks. BM25 without the id/class attributes is 1–5 pp better; the shared document format
  keeps them for the cross-encoder.

### Value-leak check on the candidate protocol (300 steps/split)

`_text_options` offers the gold TYPE/SELECT value (plus values from other steps). Re-scoring
TYPE/SELECT steps as successful only when the gold value is also a verbatim span of the task
text (a span-copy model could find it without the leak) changes step SR by 1–4 points:

| Run | task | website | domain |
|---|---|---|---|
| Oracle candidates, leaky → adjusted | 76.7 → 75.7 | 69.7 → 65.3 | 71.3 → 70.3 |
| Cross-encoder top-30, leaky → adjusted | 59.0 → **58.0** | 50.3 → **48.0** | 49.3 → **48.7** |

(41/59/57 of 300 steps are TYPE/SELECT; the gold value is a task-text span on 35/44/50.)
Still optimistic: the crop is placed around the target. A proper fix (value generation or
task-span options at train and test) belongs in SFT-e.

### SFT-e Mind2Web data (hard negatives, honest text options)

`scripts/prepare_mind2web.py --hard` (`ddcu.data.mind2web.convert_row(row, ranker)`).
- **Negatives.** The train steps are the same 10 shards and seeded crops as `train.jsonl`.
  The window elements left after `convert_row`'s filter (no other positives, no same-text
  wrappers or near-duplicates of the gold) are ranked by the cross-encoder
  (`checkpoints/ranker/minilm-m2w`, same docs and query as the ranked eval). The top 30 are
  kept. On 88 / 2589 train steps (3.4%) the gold was not ranked in and replaced the last one.
  Compared with the random negatives of the same steps, a step now has 8.5 candidates with
  the gold's role (was 4.7), 3.2 sharing a word with the gold text (was 2.6), and 1.8
  editable candidates (was 0.6).
- **Text options** (`text_options`, the same function for train and test) come only from
  what the agent can know at test time. They are spans of the task (quoted strings,
  emails, dates, times, numbers, capitalised phrases), values typed in earlier steps, and
  the `<option>` texts of `<select>`s among the candidates, with those sharing words with
  the task listed first. The cap is 12; it is applied without looking at the gold, so long
  selects can't flood the prompt. The gold value matches up to case, whitespace and
  punctuation, and the action types the option's string (`9 00 AM` → `9:00 AM`). Unmatched
  TYPE/SELECT steps are dropped from train. In test files they are kept with
  `solvable: false`, so they always fail.
- **Coverage** (TYPE/SELECT steps whose gold value is among the options): train
  **67.5%** (311/461), test_task **61.6%** (133/216), test_website **71.9%** (138/192),
  test_domain **60.2%** (390/648). In the first 300 steps of each test split: 24/41, 38/59
  and 35/57. Most misses are lowercase phrases of the task ("running shoes", "drip coffee
  maker"), inflections ("Samsung TVs" → "Samsung TV"), or values absent from the task (an
  email to sign up with, a date as `05/22/2023`). Closing this gap needs value generation
  or span copying, not more option sources.
- **Records.** `data/mind2web/train_hard.jsonl`: 2589 steps (CLICK 2278, TYPE 217, SELECT
  94; the old file had 2739 with 336 TYPE and 125 SELECT), `source: "mind2web-hard"`. The
  screenshots are the existing `data/mind2web/screens/train/` crops. Test splits for the
  ranked protocol: `data/mind2web/full/<split>_hard.jsonl` (1256 / 973 / 3826 steps, same
  steps and order as `full/<split>.jsonl`, same screenshots). Read them with
  `scripts/eval_mind2web.py --hard`. With the oracle protocol their candidates are the hard
  ones (gold forced in). In ranked mode the eval re-ranks as before and only the text
  options change. The `<select>` options there come from `convert_row`'s ranked top 30,
  which can differ by a few elements from the eval's pool (it keeps wrappers).

Two-tier cascade, SFT-d local decide → d1.3-ultra when confidence < 0.9 (held-out ×5):
**57%**, 37% of steps escalated, step latency mean 0.22 s / median 0.10 s, $0.004 per 100
episodes. Between SFT-d alone (46%, 0.12 s) and d1.3 on every step (67%, 0.29 s): on unseen
tasks the local model is often confidently wrong, so confidence gating leaves ~10 points on
the table. (A first attempt died on a network outage; `_post` now retries transport errors.)

## Two-clock policy: Qwen3.8-27B planner + SFT-d actor (MiniWoB held-out ×5, 100 ep)

`--policy planner` (`ddcu.model.planner`). The planner is `qwen/qwen3.8-27b` on OpenRouter at
low reasoning effort. It sees the task, screenshot, element list, history, and the previous
plan plus the step that went wrong. It returns JSON subgoals `{"do", "expect"}`. The actor
is the unchanged SFT-d decide readout, with the subgoal added to the task text as
`Current step: <do>` (prompts without a subgoal are unchanged). A subgoal is done after one
action, or after a d1.3-ultra yes/no check of `expect` ("check"). The planner is called again
when the check fails, local confidence < 0.9 for 2 steps, the screen is unchanged after an
action, or (eager only) the plan runs out. Calls are capped at 4 per episode. "esc" sends
steps below 0.9 to d1.3-ultra, as in the cascade. "Lazy" makes no plan at the start. The
first plan comes on the first decide step below 0.9 (or an unchanged screen), and a
finished plan is not renewed. Step latency includes the planner/check calls on the steps
that wait for them.

| Policy | Success | 38-ep subset | Step latency mean / median / p90 | Planner calls / ep | Steps with a planner call | Escalated | Cost / 100 ep |
|---|---|---|---|---|---|---|---|
| SFT-d decide | 46% | 19/38 | 0.12 s | – | – | – | $0 |
| d1.3-ultra every step | 67% | 26/38 | 0.29 s | – | – | 100% | ~$0.009 |
| SFT-d → d1.3 cascade (conf < 0.9) | 57% | 24/38 | 0.22 / 0.10 / 0.46 s | – | – | 37% | $0.004 |
| Planner (eager) | 56% | 22/38 | 1.50 / 0.45 / 3.31 s | 2.08 | 50% | 0% | $0.19 |
| Planner + check | 60% | 25/38 | 3.94 / 1.05 / 6.70 s | 2.33 | 53% | 0% | $0.23 |
| Planner + esc | 67% | 27/38 | 2.24 / 0.73 / 6.22 s | 2.00 | 49% | 33% | $0.16 |
| Planner + check + esc | 66% | 25/38 | 1.93 / 0.94 / 3.81 s | 2.15 | 53% | 29% | $0.18 |
| **Lazy planner + esc** | **72%** | **31/38** | 1.44 / **0.13** / 3.20 s | 1.09 | 27% | 29% | $0.11 |
| Lazy planner + check + esc | 65% | 27/38 | 1.06 / 0.44 / 2.49 s | 1.33 | 32% | 28% | $0.12 |
| Lazy planner + esc, ≤2 calls/ep | 67% | 30/38 | 0.90 / 0.11 / 1.92 s | 0.86 | 21% | 27% | $0.08 |

(Haiku 5.5: 32/38 on the subset.) Go/no-go (≥70% with planner calls on ≤20% of steps) is
**not met**. Lazy + esc reaches 72% but calls the planner on 27% of steps. Capping it at 2
calls lands at 21% of steps and 67%. With 100 episodes the standard error is about ±4.5 pp,
so 67% vs 72% is not clearly different. Total spend for these runs, probes and smoke tests: ~$1.1.

**Latency.** A planner call takes 2.2–6.6 s on average, depending on the run (OpenRouter
variance; low effort). The actor takes 0.10–0.13 s, or 0.22–0.31 s per step with d1
escalation. A d1 check takes 0.12–0.39 s per step. Lazy planning keeps the median step at
the local speed (0.11–0.13 s). The eager variants pay for a planner call on step 1 of every
episode.

**Per task (successes /5, lazy + esc vs SFT-d / d1.3).** Wins over both: drag-shapes 5 vs
1/1, drag-sort-numbers 5 vs 0/1, tic-tac-toe 5 vs 2/3, social-media-some 1 vs 0/0. Ties d1
and beats SFT-d: click-checkboxes-soft 5 (2/5). Beats SFT-d, below d1: social-media 4 (0/4),
scroll-text-2 3 (1/4), click-shades 2 (0/3), copy-paste-2 2 (0/5). Below d1 only:
book-flight-nodelay 0 (0/1). No system solves book-flight or daily-calendar. Those two
tasks take 47 of the 109 planner calls (unchanged-screen replans on date pickers and
autocomplete).

**Findings.**
- The planner helps the most on drag and multi-step click tasks, where it names the targets
  that SFT-d cannot find on its own.
- The planner can't fix actor mistakes. SFT-d was never trained with a `Current step` line
  and often ignores it: "scroll the textarea" → click, "click the input field" → types "2",
  "press Ctrl+V" → click. That is why copy-paste-2 is 0/5 for eager planner + esc, while d1
  alone gets 5/5 with the same plan shape.
- The d1 subgoal check was never a reliable net gain. It adds 4 pp without escalation and
  loses 1–7 pp with it. Many of its "no" answers are right: book-flight date fields left
  empty. Others are about outcomes the screen can't show, such as the opponent's reply, "the
  page confirms the action is submitted", or a share button looking active. Those trigger
  needless replans (69–76 per run eager, 31 lazy).
- The unchanged-screen trigger fires falsely after Ctrl+C and on widgets that only change
  inside a popup.
- Eager planning can't meet a 20% call budget here. Episodes average about 4 steps, so even
  one call per episode is about 24% of steps.

**Next.** (1) Train the actor on `Current step` subgoals: planner subgoals plus teacher
actions on the train split (Apache-2.0 planner, so allowed). This is the main limit seen
here. (2) Skip the unchanged-screen trigger after key presses, and stop replanning after
2 unchanged-screen replans in an episode. (3) Lazy + esc with the first trigger at a lower
confidence (e.g. 0.7), to trade calls against success. (4) Run 10 seeds before any go/no-go
call, since the 67–72% spread is within noise. Evaluation only; no planner output was
written as training data.

## Backbone candidates: GUI-specialised open models ≤ 4B (2026-12-03)

Can a GUI-specialised small model replace Qwen3-VL-2B as the starting backbone? Everything
at inference must still be a model we fine-tune ourselves. Evaluation only; nothing was trained.

### Candidates (published numbers from each model card or report)

| Model (HF id) | Licence | Architecture | Loads with `backbone.py` | SS-v2 | SS-Pro | Agent benchmarks |
|---|---|---|---|---|---|---|
| `inclusionAI/UI-Venus-1.5-2B` | Apache-2.0 | Qwen3-VL-2B, untied `lm_head` (2.44B params) | yes | 92.8 | 57.7 | AndroidWorld 55.6, WebVoyager 56.4 |
| `Tongyi-MAI/MAI-UI-2B` | Apache-2.0 | Qwen3-VL-2B | yes | 92.5 | 57.4 (62.8 with zoom-in) | AndroidWorld 49.1 |
| `mPLUG/GUI-Owl-1.5-2B-Instruct` | MIT | Qwen3-VL-2B | yes | 89.7 | 57.8 | OSWorld-Verified 43.5, AndroidWorld 67.9 |
| `mPLUG/GUI-Owl-1.5-4B-Instruct` | MIT | Qwen3-VL-4B (4.44B) | yes, but bf16 is ~8.9 GB > 8 GB | 93.2 | 66.8 | OSWorld-Verified 48.2, AndroidWorld 69.8 |
| `Hcompany/Holo2-4B` | Apache-2.0 on the HF card (H's models page says CC BY-NC 4.0: check before use) | Qwen3-VL-4B-Thinking | yes, > 8 GB in bf16 | 93.2 | 57.2 | WebVoyager 80.2 |
| `stepfun-ai/GELab-Zero-4B-preview` | Apache-2.0 | Qwen3-VL-4B | yes, > 8 GB in bf16 | – | – | mobile agent; no grounding numbers found |
| Step-GUI-4B (StepFun) | weights not on HF | Qwen3-VL-4B | – | 93.6 | 60.0 | – |
| `vocaela/KV-Ground-4B-BaseQw3vl` | **CC BY-NC-SA 4.0** (non-commercial, excluded) | Qwen3-VL-4B | yes, > 8 GB in bf16 | 94.6 | 63.2 | – |
| `Hcompany/Holo-3.1-0.8B`, `Holo-3.1-4B` | Apache-2.0 | Qwen3.5 (`qwen3_5`) | not tested (different architecture) | – | – | small sizes not reported |
| `microsoft/Fara1.5-4B` | MIT | Qwen3.5-4B | not tested (different architecture) | – | – | WebVoyager 80.8, Online-Mind2Web 57.3 |
| *Qwen3-VL-2B-Instruct (ours)* | Apache-2.0 | – | – | 85.6 | 40.6 | (as reproduced in the UI-Venus-1.5 report) |

The 2B candidates are fine-tunes of Qwen3-VL-2B, so `AutoModelForImageTextToText`, the
decide readout and the LoRA code run on them unchanged. The 4B models are 4.44B params, about
8.9 GB in bf16. They would need 4-bit loading on the RTX 5060 for both evaluation and
deployment, so none were run here. The Qwen3.5-based releases (Holo-3.1, Fara1.5, UI-Venus-2)
use a different model class. Our decide, loop and S1 code reaches into Qwen3-VL internals, so
those would need porting work.

### ScreenSpot-v2, the same 300 examples (seed 0, 2048 visual-token cap, RTX 5060)

Each model uses its official grounding prompt (`--prompt venus|maiui|guiowl`, see
`ddcu.data.grounding.GROUNDING_PROMPTS`), with greedy decoding. The results and per-example
predictions are in `runs/compare/screenspot_<name>.json`.

| Model / prompt | All | Mob text | Mob icon | Desk text | Desk icon | Web text | Web icon | Median latency (s) | Gen tokens | vs SFT-d (McNemar) |
|---|---|---|---|---|---|---|---|---|---|---|
| SFT-d, `point_2d` (reference) | 86.3% | 96.9 | 79.6 | 94.3 | 72.4 | 89.4 | 78.4 | 1.04 | 16.8 | – |
| UI-Venus-1.5-2B, official `[x,y]` | 90.7% | 96.9 | 88.9 | 94.3 | 93.1 | 89.4 | 82.3 | 0.90 | 10.8 | 23 vs 10, p = 0.035 |
| **UI-Venus-1.5-2B, our `point_2d` prompt** | **92.0%** | 96.9 | 88.9 | 94.3 | 89.7 | 93.9 | 86.3 | ~0.9* | 10.8 | 25 vs 8, p = 0.005 |
| MAI-UI-2B, official (reasons first) | 90.7% | 98.5 | 81.5 | 94.3 | 82.8 | 98.5 | 82.3 | 2.37 | 50.1 | 24 vs 11, p = 0.04 |
| GUI-Owl-1.5-2B, official tool call | 86.7% | 96.9 | 77.8 | 88.6 | 82.8 | 86.4 | 84.3 | 2.33 | 34.8 | 23 vs 22, p = 1.0 |

- **Latency.** Another job (`loop_precheck.py`) and CPU-heavy processes shared the machine
  during these runs. A rerun of SFT-d on the same 300 examples reproduced 86.33% exactly, but
  its mean latency rose from 0.94 s to 1.69 s. So latency is the median of a back-to-back
  re-timing on the first 50 examples, and only the ordering is reliable.
  - For comparison, the first full UI-Venus run gave a 0.93 s median and the original SFT-d
    run a 1.00 s median.
  - \*UI-Venus with our `point_2d` prompt emits the same 10.8 tokens, so its latency should
    match; that run measured 1.56 s median under contention.
  - MAI-UI and GUI-Owl are about 2.6× slower than UI-Venus because they emit 3–5× more tokens.
- **UI-Venus-1.5-2B** answers our `point_2d` prompt with a bare `[x,y]` (298 of 300 answers).
  It does not use our JSON keys, but the answers are in the same 0–1000 frame, and `parse_point`
  reads them. Its gain over SFT-d is almost all on icons: desktop icon 93 vs 72, mobile icon
  89 vs 80. Text targets are tied.
- **MAI-UI-2B** is as accurate as UI-Venus, but it always writes a `<grounding_think>` line
  before the answer (about 50 tokens).
- **GUI-Owl-1.5-2B** does no better than SFT-d on this subset. Its published 89.7 is the
  lowest of the three 2B models.

### MiniWoB held-out, decide readout, zero-shot (20 tasks × 5 seeds)

`runs/v2/ui-venus-1.5-2b/`. The prompts, choices and action space are the same as for every
other row.

| Model | Held-out success | evaluation | multistep | drag | keyboard | First-step ECE (n=30) | Median step latency |
|---|---|---|---|---|---|---|---|
| Base Qwen3-VL-2B | 31% | 83% | 11% | 0% | 0% | 0.13 | 0.079 s |
| **UI-Venus-1.5-2B** | **33%** | 83% | 15% | 0% | 0% | 0.06 | 0.126 s |
| SFT-d | 46% | 83% | 36% | 10% | 0% | 0.14 | 0.091 s |

UI-Venus matches the base on every task except login-user (5/5 vs 3/5). It gets none of
SFT-d's gains on email-inbox-forward-nl (0 vs 5/5), tic-tac-toe, click-checkboxes-soft,
drag-shapes and scroll-text-2. Its GUI training does not carry over to our choice-label
readout without SFT. Its step-latency tail (p90 1.1 s) comes from the shared machine;
the readout is one forward pass, as for the base.

### Recommendation: stay on SFT-d for now, and run one SFT trial on UI-Venus-1.5-2B

- **UI-Venus-1.5-2B is the only candidate worth a trial.** It is Apache-2.0 and has the
  same architecture. It scores +5.7 pp over SFT-d on ScreenSpot-v2 with our own replay prompt
  (p = 0.005), and +6.7 pp over base Qwen3-VL-2B (85.3%) with no training at all. It is also the
  fastest text grounder measured here. MAI-UI ties on accuracy but costs 2.6× the latency.
  GUI-Owl-1.5-2B adds nothing on grounding.
- **Zero-shot it is no better as a decider:** 33% vs base 31%. All of SFT-d's +15 pp came
  from our SFT. Whether "Venus + our SFT" beats SFT-d on held-out MiniWoB (stuck at 46–49%
  across SFT-c → rl-b → SFT-d) is the open question. Only a training run can answer it.
- **What a switch would need:**
  1. **SFT.** Run the SFT-d recipe (MiniWoB v2 traces + Mind2Web train + OS-Atlas `point_2d`
     replay, 2500 steps, ~$5.5 on H100) with `model_id=inclusionAI/UI-Venus-1.5-2B`. Start
     from Venus directly and skip S2: Venus already has GUI mid-training, and S2-c's Box head
     scores 77% on ScreenSpot, below Venus's text output. The replay prompt can stay as it is.
     Replay targets could use Venus's bare `[x,y]` instead of `{"point_2d": ...}`, so the
     model is not pushed toward a new answer format.
  2. **Downstream refits.** S4 temperature and gate (`ddcu.gate.calibration`), the S1 screen
     tokenizer scorer (trained on our backbone's hidden states), any RL stage, and the
     Mind2Web evals.
  3. **Code.** The model-id defaults are hard-coded in 11 places (`BackboneConfig`,
     `SFTConfig`, `S2Config`, `S1Config` and the scripts). No code assumes tied embeddings;
     Venus's separate `lm_head` is used as-is by the readout.
- **Go/no-go for the switch.** Venus-SFT should beat SFT-d on held-out MiniWoB by more than
  the ~±5 pp noise at 100 episodes (use 10 seeds), and keep ≥ 90% on this ScreenSpot subset.
  Otherwise stay on Qwen3-VL-2B.
- **4B models.** GUI-Owl-1.5-4B (MIT; 93.2 / 66.8 published) is the strongest licence-clean
  option, but it needs 4-bit loading on the 8 GB card. Revisit only if the deployment GPU grows.

## ECHO pilot: looped workspace (docs/research/opus.md §3)

**Implementation.** `ddcu.model.loop`, with training in `ddcu.train.sft_loop` and
`--loop-*` flags in `scripts/train_sft.py`. Details are in docs/training.md under
"Looped-workspace training".
- The workspace is 4 think slots, 2 point-evidence slots and R (the ":" of "Answer:").
- The prompt runs once. The workspace attends to keys and values rebuilt from each layer's
  captured input.
- The block repeats; the coda runs on R alone after every iteration.
- Point evidence is the mean layer-11 output over the top-2 choices' choice line and element
  line.
- A workspace token attends to the other workspace tokens through a zero-initialised gate,
  per layer and head. The injection A (rank 64) is also zero-initialised. With K = 1, R's
  computation is therefore exactly the decide readout.
  - `tests/test_loop.py` checks this on the tiny backbone: max |Δ logit| < 1e-5.
  - `tests/test_sft.py` checks it on a left-padded batch: K = 1 gives the plain decide
    loss.

**Pre-checks (§3.0 items 1–2), SFT-d, 500 decide prompts (200 MiniWoB train + 300 Mind2Web
test_task oracle), Modal A10 (`runs/loop_precheck_modal.log`).**
- K = 1 agrees with the plain readout on 100% of prompts (max |Δ logit| 0.375, bf16).
- Plain accuracy is 84.4% overall: MiniWoB 94.5%, Mind2Web 77.7%.
- Layer angles at the readout position (degrees, layers 0–27): 89 29 27 27 24 25 25 23 29 26
  20 18 18 22 24 23 24 28 22 25 19 26 19 16 19 12 12 40. The flattest 6-layer window is
  21–26 and the flattest 4-layer window is 23–26.
- Every block is loop-tolerant untrained. Across all 6- and 4-layer blocks, K = 2 is within
  −0.6 / +1.4 pp of K = 1. Middle-to-late blocks gain slightly even untrained: 6-layer 16–21
  +1.0, 9–14 and 10–15 +0.8, 12–17 +0.6; 4-layer 14–17 +1.4. All of these are within noise
  at n = 500 (SE ≈ 1.6 pp).
- **Chosen block: 16–21** (`--loop-start 16`). It is the best 6-layer K = 2 result and adjoins
  the flat region.
- (A local run was stopped by a GPU-memory watchdog: the 8 GB card also drives the
  display, so model jobs run on Modal.)

**Launch (H100, batch 16, 1,200 steps, 1 h cap).**
- Init is SFT-e merged, and the data mix is SFT-d's plus `data/mind2web/train_hard.jsonl`
  (source `mind2web-hard`, 2,589 records).
- Compression-aware training is as in SFT-d.
- Evaluation every 300 steps on 100 val records, to fit the hour.
- The control and loop runs differ only in K: same workspace, parameters, hinge and data.
- Before launching:
  - `uv run scripts/merge_adapter.py <sft-e adapter> checkpoints/merged/sft-e`, then upload
    it to the volume under the same path;
  - `uv run modal run modal_app.py::upload_traces`, for `train_hard.jsonl` and its
    screenshots.
- The block is the opus default 12–17 until the pre-check picks one.

Control (K = 1):

    uv run modal run --detach modal_app.py::sft --spawn --run echo-control --timeout 3600 --flags "--model-id checkpoints/merged/sft-e --traces data/teacher/traces_v2_train.jsonl data/teacher/traces_v1_valid_train.jsonl data/self/traces_v1_valid_train.jsonl data/mind2web/train.jsonl data/replay/grounding_train.jsonl data/mind2web/train_hard.jsonl --source-weights teacher=1 self=1 mind2web=1 mind2web-hard=1 grounding=0.5 --steps 1200 --batch-size 16 --grad-accum 1 --scorer checkpoints/s1/s1-sft-a/scorer_last.pt --compress-prob 0.5 --num-workers 7 --eval-every 300 --val-limit 100 --loop-k 1 --loop-start 12 --loop-layers 6 --loop-hinge 0.5 --loop-margin 1.0 --loop-lr 5e-4"

Loop (K ~ U{1..6}, deep supervision w_k ∝ k):

    uv run modal run --detach modal_app.py::sft --spawn --run echo-loop --timeout 3600 --flags "--model-id checkpoints/merged/sft-e --traces data/teacher/traces_v2_train.jsonl data/teacher/traces_v1_valid_train.jsonl data/self/traces_v1_valid_train.jsonl data/mind2web/train.jsonl data/replay/grounding_train.jsonl data/mind2web/train_hard.jsonl --source-weights teacher=1 self=1 mind2web=1 mind2web-hard=1 grounding=0.5 --steps 1200 --batch-size 16 --grad-accum 1 --scorer checkpoints/s1/s1-sft-a/scorer_last.pt --compress-prob 0.5 --num-workers 7 --eval-every 300 --val-limit 100 --loop-k 6 --loop-k-random --loop-start 12 --loop-layers 6 --loop-hinge 0.5 --loop-margin 1.0 --loop-lr 5e-4"

Watch `checkpoints/sft/echo-*/metrics.jsonl`: `loop_k` in train rows, and `decide_acc_k1..k6`
in val rows, the free K curve.

Evaluation (§3.2), after merging each adapter; `loop.pt` is copied along:
- `eval_mind2web.py --model-id checkpoints/merged/echo-loop --data-root data/mind2web/full --candidates ranked --top-k 30 --loop-k {1,2,4,6,8}`,
  plus `--loop-halt` for the stability-halting row. Run it with `--loop-k 1` on echo-control.
- `run_baseline.py --policy loop --loop-k 6 [--loop-halt] --model-id checkpoints/merged/echo-loop --split heldout --seeds 10`.
  The summary reports `loop.mean_k`.

Timing risk: SFT-d's 2.3 s/step × 1,200 is ~46 min before evals and loop overhead, so the
loop run may hit the 1 h cap. A capped run keeps its step-900 checkpoint.

## Bug-injection environment (MiniWoB, 2026-12-03)

**What it is.** `ddcu.env.bugs` injects one seeded fault into a running MiniWoB page through JS.
It is bound to one trigger element right before the action under test. It hooks capture-phase
listeners and acts only on events whose target is inside the trigger, so actions on other
elements stay clean. `ddcu.env.transitions` replays gold teacher actions (same task and seed).
It runs each step as a gold action on the clean page and again with one bug, plus agent mistakes
and benign look-alikes. Each variant gets its own reset and prefix replay. Every screen is read
400 ms after the action (the deadline). A bugged run is kept only if the bug fired and its
screen differs from the clean run's. Each pair shares one "before" screenshot.
- Scripts: `scripts/collect_transitions.py` (train or held-out split) and
  `scripts/eval_bugs.py` (benchmark). Tests: `tests/test_bugs.py`.
- Output: `data/transitions/{train,heldout}/transitions.jsonl` plus `images/<pair_id>/*.png` and
  `summary.json`. A record has before/after paths, the action, candidates before and after, the
  label (`clean` | `agent_mistake` | `bug:<family>`), the injection (family, variant, trigger
  and affected ref, exact description), `hard_negative`, reward and terminated. Late-update
  bugs also store `after_settled`.
- Page stabilisation, applied to clean and bugged runs alike:
  - the text caret is hidden, since it blinks (~15 px between frames);
  - "#" is pushed to history once, because `a:visited` styling otherwise changes after the
    first run in a browser.

| Family | Variants (what the label says went wrong) |
|---|---|
| dead_control | swallow: clicks/keys on the trigger do nothing |
| wrong_target | neighbor: the click or typing lands on the nearest look-alike element |
| stale_state | late: the effect shows after 1,200 ms, past the deadline; frozen: typed text is stored but never drawn |
| wrong_value | truncate / case: typed text is cut short or its case swapped; wrong_row: a checkbox toggles the adjacent row |
| layout | occluder: after the action, a grey box covers a neighbouring control; shift: a neighbour moves (6, 12) px |
| navigation | nowhere: a button or link does nothing and resets the form; wrong_view: it shows "404 Page not found" |

Hard negatives (never labelled bug):
- **benign_delay** (clean): the correct effect arrives after 150 ms, within the deadline. It
  uses the same mechanism as stale_state/late.
- **intended_noop** (clean): clicking the previous step's element again (a selected radio, the
  open tab, the field just typed into). Kept only if the screen stays the same.
- **validation** (agent_mistake): clicking submit before a text field is filled. The page
  answers "Please fill in all fields."
- **lookalike** (agent_mistake): the nearest same-role element on the clean page.
- **unfired_bug** (agent_mistake): the look-alike click on a page whose bug sits on the gold
  target. It must not fire.

**Counts.**
- Train: 63 train tasks, 2,642 gold steps, 8,472 transitions. 4,216 clean (2,642 gold + 887
  benign_delay + 687 intended_noop), 1,997 agent_mistake, 2,259 bug.
  - Bugs by family: dead_control 502, stale_state 493, wrong_target 425, layout 345,
    navigation 314, wrong_value 180. wrong_value applies only to typing and checkboxes.
  - Dropped because the bug didn't change the screen: layout 560, wrong_target 318,
    wrong_value 72, stale_state 64, dead_control 28. Most are terminal clicks, whose next
    screen is blank either way.
  - 275 runs failed (an earlier prefix step ended the episode). Only 4 prefix replays drifted
    from the clean run.
- Held-out benchmark: the 7 held-out tasks with gold traces in `heldout_traces.jsonl`
  (click-button, click-checkboxes-soft, click-dialog-2, click-link, enter-text, focus-text,
  login-user), 161 gold steps, up to 3 bugs per step. 846 transitions: 266 clean, 168
  agent_mistake, 412 bug.
  - Bugs by family: dead_control 78, stale_state 78, wrong_target 72, layout 68, wrong_value
    67, navigation 49.
  - The other 13 held-out tasks have no gold traces yet.
- Throughput: about 0.75 transitions/s per Chrome worker (most of it is the 400 ms deadline
  wait). 6.1/s with 8 workers, so the train set takes 23 min. No GPU used.

**Pixel-difference baselines on the held-out benchmark** (`data/transitions/heldout/eval_baselines.json`).
- `unchanged_is_bug`: a screen unchanged after the action (≤ 8 changed pixels) is a dead control.
- `change_off_target`: unchanged means dead_control; a change that misses the target box (and
  isn't a new view) means wrong_target.

| | unchanged_is_bug | change_off_target |
|---|---:|---:|
| any-bug precision / recall | 0.42 / 0.14 | 0.60 / 0.29 |
| dead_control P / R | 0.20 / 0.35 | 0.20 / 0.35 |
| wrong_target P / R | – / 0 | 0.42 / 0.39 |
| stale_state, wrong_value, layout, navigation recall | 0 | 0 |
| false alarms: clean / agent_mistake | 0.17 / 0.19 | 0.17 / 0.21 |
| false alarms: intended_noop / lookalike / unfired_bug | 1.00 / 0.23 / 0.32 | 1.00 / 0.27 / 0.32 |
| false alarms: benign_delay / validation | 0 / 0 | 0 / 0 |

- Even a dead control usually changes some pixels: only 27 of 78 leave the screen unchanged.
  `core.elementClick` focuses the trigger, the injection blurs it, and the previously focused
  field loses its focus ring.
- The baselines' false alarms all come from no-op screens: intended no-ops and mis-clicks on
  static text. A verdict function has to tell "the app ignored me" from "nothing was meant to
  happen". The pairing (the clean run of the same action) is in the data for training that.

## SFT-e: subgoals, own planner, honest Mind2Web, and the UI-Venus backbone (2026-12-03)

Same data mix and 3,000 steps for both runs. Held-out MiniWoB has 20 tasks × 10 seeds; since tasks are the real unit, the uncertainty is about ±7 pp.

| Checkpoint | Held-out MiniWoB (decide) | + own planner (lazy, 0.9) | ScreenSpot-v2 (300) | Mind2Web honest top-30 step SR (task / website / domain) |
|---|---|---|---|---|
| SFT-d (previous best) | 46.0% (n=100) | – | 86.3% | 55.7 / 45.3 / 43.0 |
| SFT-e Qwen3-VL-2B, step 1,500 | 47.5% | – | – | 52.7 / 43.0 / 43.0 |
| SFT-e Qwen3-VL-2B, step 3,000 | 48.0% | 48.5% | 87.7% | 56.3 / 47.0 / 42.0 |
| **SFT-e UI-Venus-1.5-2B, step 3,000** | **55.5%** | **58.0%** | **91.7%** | **55.0 / 49.3 / 47.0** |

- **Recipe:** subgoal following, our own planner text, honest hard Mind2Web, and grounding replay barely moved the Qwen model, which went from 46% to 48%.
- **Backbone:** UI-Venus gains +7.5 pp on the same data. The gains come from a few tasks: copy-paste-2 went from 0 to 10, click-checkboxes-soft 0 to 4, social-media 3 to 6 and tic-tac-toe 1 to 3. scroll-text-2 fell from 8 to 4. UI-Venus is the new base.
- **Own planner:** helps UI-Venus (+2.5 pp) but not Qwen.
- **Early stopping:** step 1,500 and step 3,000 score the same on held-out MiniWoB (47.5% vs 48.0%). The second half of training bought nothing on unseen tasks, while train-set val decide loss rose from 0.25 to 0.31. Use `--patience 2` with `--eval-every 500` from now on.
- **Still 0/10 on every checkpoint:** book-flight, click-shades, daily-calendar.

## TestBench v0: first model baseline (2026-12-03)

The product benchmark (`bench/`, `scripts/run_testbench.py`) has 8 MIT-licensed web apps, 75 flow instances and 102 injected bugs. SFT-e-venus ran on the clean flows only (Modal A10, 392 s):

| Policy | Flow pass at the end | Flow passed at some step |
|---|---|---|
| Hand-written oracle | 100% | 100% |
| Keyword clicker (scripted) | 26.7% | – |
| **SFT-e-venus** | **34.7%** | **57.3%** |

By app (final / ever passed / runs): conduit 9/13/13, notes 5/6/6, sb-admin 6/11/12, expenses 2/4/9, kards 2/4/8, todomvc 2/5/27.

- **The model doesn't know when to stop.** Our training tasks end by themselves on success, so it never learned DONE. It keeps acting after finishing and often undoes its work, which explains the gap between 57% and 35%. Training data needs explicit DONE steps.
- **TodoMVC:** the model types two todos into the box without pressing Enter in between, so they merge into one ("buy milkwalk dog"). It doesn't know the add-on-Enter convention.
- **Telemetry false alarms on clean flows:** 9.3%.

## App factory v1 (2026-12-03)

There are 252 apps in `apps/factory/`: 249 written by 8 Sonnet writers plus 3 examples. 216 are for training and 36 are held out by name hash. Every app passes `validate_apps.py` on 5 or more seeds. About 63% use the phone size (375x667) and the rest desktop (800x600). They average about 5.5 oracle steps, and almost all are recoverable.

**Baseline before factory training:** SFT-e-venus on the 36 held-out factory apps × 5 seeds (decide, 10-step budget) succeeds **28.3%** of the time, using 8.5 steps on average. 17 of the 36 apps are never solved, mostly copy-paste, bulk-select and keyboard flows.

## SFT-f: factory traces with DONE steps (2026-12-04)

UI-Venus-1.5-2B, the SFT-e mix plus 27.6k factory oracle records (40% of draws, including a DONE
step on each success screen). Stopped by hand at step 3470 (val peaked at 2500: decide acc 93.7%);
evaluated at step 2500.

| Benchmark | SFT-e-venus | SFT-f-venus |
|---|---|---|
| Held-out factory apps (36 × 5) | 28.3% | **60.0%** |
| MiniWoB held-out (20 × 10) | 55.5% | 58.5% |
| Planner (local, lazy) | 58.0% | 54.5% |
| ScreenSpot-v2 (300, text) | 91.7% | 91.3% |
| Mind2Web honest step SR (task / website / domain) | 55.0 / 49.3 / 47.0 | 51.7 / 50.0 / 43.7 |
| TestBench clean, flow passes at the end | 34.7% (33.3% rerun) | **69.3%** |
| TestBench clean, check passed at some step | 57.3% (56.0%) | 76.0% |
| Runs ended by the model's own DONE | 2 / 75 | 66 / 75 |

- The DONE examples worked: the model now stops by itself, and the gap between "passed at some
  step" and "passed at the end" shrank from 23 to 7 pp. Factory episodes ending in DONE: 3 → 53 of 180.
- The TestBench "rerun" column uses the new quiet-page settle (below); both SFT-f and the rerun use it.
- Mind2Web's domain split dropped 3.3 pp with its smaller share of draws; watch it.

### Faster evals
- `WebEnv` waits for a quiet page (no DOM change for 0.1 s, no running finite animation, no
  pending fetch/XHR; 0.1–2.25 s) instead of a fixed 0.25 s. Oracle on TestBench: 0.61 → 0.41 s
  per step, identical pass/fail and bug reports on all 286 runs.
- `run_baseline.py --workers N` and `run_testbench.py --workers N` run N browsers on one model
  (one `act` at a time). TestBench clean with 4 browsers: 169 s end to end including container
  start; factory held-out ×5: ~8 min.

## Failure analysis for training (2026-12-04)

**MiniWoB held-out, DAgger r1 (60.0%).** Remaining failures by type:
- Reasoning about content, confident but wrong: click-shades 0/10 (match shape/color),
  click-checkboxes-soft 5/10 (synonyms), tic-tac-toe 4/10 (strategy), social-media-some 1/10
  (count how many to act on). Recovery data doesn't fix these; they need data that teaches the inference.
- Unfamiliar widgets, low confidence and looping: daily-calendar 0/10 (scroll up/down
  oscillation at p≈0.2–0.35, hits max steps), drag-sort-numbers 1/10 (repeats the same drag),
  drag-shapes 4/10.
- Long forms with autocomplete and date widgets: book-flight 0/10, book-flight-nodelay 2/10.
  The fields are typed right, then the model loops on the search and result controls and
  says DONE or runs out of steps.
- Low confidence marks most of these failures (a usable signal for retry or replan).

**Factory held-out, SFT-f (60.0%).** 53 of 72 failures end with a **premature DONE**. Once
the model learned DONE, it overused it; DAgger labels premature DONEs, so check r1 here first.
Weakest skills: drag 20%, copy-paste 32%, tabs 48%, keyboard-shortcut 49%; strongest:
table 87%, select-dropdown and date-picker 80%. Desktop-size apps 45% vs phone-size 69%.

**TestBench clean, SFT-f (69.3%).** 23 failures: 15 premature DONE, 5 passed and then broke
it with extra actions, 3 ran out of steps. Expenses (5 of 23) uses native `<select>`, which
WebEnv does not offer as a choice: the model types the option text into a nearby field. That is a
harness gap to fix before reading more into that app.

**Next training targets:** premature DONE (DAgger), drag and copy-paste data, desktop-size
apps, native `<select>` support in WebEnv, and content-inference tasks (factory apps where
the right target needs a comparison or count).

## DAgger rounds 1–2 (2026-12-04)

**Setup.** `scripts/harvest_dagger.py` (`ops/harvest_dagger.sh`): the model acts on the 216
train factory apps × 20 seeds, and each app's oracle labels every step. Kept steps are
disagreements, all steps after the first mistake, and DONE on success screens (plus up to two
overshoot screens). Each harvest costs ~$1.20 (4 × A10, ~16 min).
- r1: SFT-f acts, seeds 300+. 72% of episodes clean, 8,625 records. sft-g-dagger1 is trained
  from SFT-f on the SFT-f mix + r1; step 1000 was picked by val.
- r2: sft-g acts, seeds 400+. 76% clean, 8,325 records, 200 missed DONEs on success screens.
  sft-h-dagger2 is trained from SFT-f (fresh LoRA) on the SFT-f mix + r1 + r2 (`factory=0.47
  dagger=0.8`, ~30% DAgger), 1,500 steps. `ops/select_step.sh` picked step 750 by must-stop
  factory success (steps 500–1500: 57.2 / 62.2 / 60.6 / 61.7 / 61.1%).

| Model | Factory | Factory must-stop | MiniWoB | Planner | ScreenSpot | Mind2Web step SR (task/web/domain) | TestBench final / passed_at |
|---|---|---|---|---|---|---|---|
| SFT-f (step 2500) | 60.0 | 60.0 | 58.5 | 54.5 | 91.3 | 51.7 / 50.0 / 43.7 | **69.3** / 76.0 |
| sft-g-dagger1 (step 1000) | 68.3 | 62.8 | 60.0 | 58.0 | 92.0 | 53.3 / 49.3 / 44.3 | 58.7 / 76.0 |
| sft-h-dagger2 (step 750) | **72.2** | 62.2 | 57.5 | 52.5 | 90.7 | 52.3 / 50.0 / 41.0 | 57.3 / 66.7 |

How the must-stop factory episodes end (180 each) and the TestBench clean runs (75 each):

| Model | Factory: success / early DONE / never stopped / other | TestBench: pass / early DONE / passed then broke / out of steps |
|---|---|---|
| SFT-f | 108 / 52 / 7 / 13 | 52 / 15 / 5 / 3 |
| sft-g-dagger1 | 113 / 28 / 32 / 7 | 44 / 9 / 13 / 9 |
| sft-h-dagger2 | 112 / 21 / 44 / 3 | 43 / 13 / 7 / 12 |

**Result: negative for stopping.** DAgger raises factory success when the page ends the
episode (60 → 72%), but with the model required to stop it stays at ~62%. Premature DONEs turn
into episodes that never stop, and TestBench falls from 69.3% to ~58%. SFT-f stays the best
model for real apps.
- Never-stopped r2 episodes (44): 21 repeat one or two actions over their last six steps
  (e.g. clicking the same seat or button). They cluster on the weak skills: drag, copy-paste,
  bulk rename, zip, properties dialogs. Normal minus must-stop success (130 − 112) puts at most
  ~18 of them as solved but not stopped. The rest are stuck on tasks the model can't do.
- Why: DAgger labels every post-mistake state with the oracle's next action, never DONE, so
  "keep acting" dominates off-policy states. The model has no label for "stuck, stop and
  report"; recovery data alone can't teach giving up.
- Next: (1) a calibrated "task complete?" Bool head (SPEC §3.3), trained on success vs
  non-success screens and used as the stop rule, instead of DONE as one of the choices;
  (2) a give-up/fail label for loops (same action ×3 at low confidence), which also suits UI
  testing, where "couldn't complete" is a finding; (3) skill data for drag and copy-paste,
  where most loops happen.

## History text v2: unambiguous targets and "no change" (2026-12-04)

**Change** (`ddcu.env.history`, both browser envs). A history line names its target with its
centre when another element on the screen has the same short name (30% of factory history
lines). Actions that leave the element list unchanged get `-> no change`, and identical
consecutive lines merge into `(xN)`. `scripts/rewrite_history.py` re-rendered the oracle,
teacher and self traces offline (`*_h2.jsonl`; 26,666 of 27,586 factory records, the rest
lack earlier steps). Both DAgger harvests were rerun with the same models and seeds
(`data/dagger/h2r1`, `h2r2`; clean 71.3% / 72.8% vs 72.5% / 75.9% before).

**A/B.** sft-i-history uses sft-h-dagger2's recipe (from SFT-f, same mix and weights, the
1,500-step schedule) and was stopped at step 750, the step picked for sft-h. Only the history
format differs. Val decide_acc 93.3% (sft-h 92.7%).

| Model | Factory | Factory must-stop: success / early DONE / never stopped (loops) / other | TestBench final / passed_at | TestBench: early DONE / passed then broke / out of steps |
|---|---|---|---|---|
| SFT-f | 60.0 | 108 / 52 / 7 (4) / 13 | **69.3** / 76.0 | 15 / 5 / 3 |
| sft-h-dagger2 s750 | **72.2** | 112 / 21 / 44 (21) / 3 | 57.3 / 66.7 | 13 / 7 / 12 |
| sft-i-history s750 | 62.8 | 109 / 37 / 24 (14) / 10 | 62.7 / 74.7 | 10 / 9 / 9 |

(Loops: the same one or two actions over the last six steps.)

**Result: mixed.** The history text cuts never-stopped episodes from 44 to 24 and raises
TestBench by 5.4 points over sft-h, but the balance moves back toward early DONE (normal-mode
factory 72.2 → 62.8%, early DONEs 21 → 37). It is still below SFT-f on TestBench. Copy-paste
apps gained (checkin-code-copy +3, location-paste +2, invite-code-copy +2 of 5); losses are
spread thinly. The history alone doesn't settle when to stop; the model still has no stop
signal of its own. That points again to a separate "task complete?" head, with the step
history (or a learned step memory) as one of its inputs.

## Task-complete head on frozen SFT-f, and native `<select>` (2026-12-05)

**Head** (`ddcu.gate.completion`, `CompletionPolicy`). A logistic regression over SFT-f's
readout hidden state (2048-d), the gate features and its own P(DONE). It answers DONE at
P(complete) >= threshold; otherwise it takes the best non-DONE choice. Features come from
`scripts/completion_label.py` (2 × A10, ~$0.5) on 16,222 states: factory oracle traces (every
final DONE state, every state just before it, 25% of the rest) and DAgger r1 (SFT-f's own
mistakes). Labels: complete = the trace step is DONE. Fitted by `scripts/completion_fit.py`,
5 folds with apps held out, l2 0.01. Evals use `--history v1`, the format SFT-f was trained on.

Offline (cross-validated): AUROC 0.992, but nearly all of that is the easy oracle states. On
DAgger states, the ones that matter live:

| Stop rule | Complete screens stopped on | Incomplete screens stopped on |
|---|---|---|
| SFT-f's own DONE | 96.3% | 25.2% |
| head >= 0.7 | 75.6% | 10.6% |
| head >= 0.9 | 56.5% | 4.2% |

Live (`ops/eval_completion.sh`; factory held-out ×5, must stop; TestBench clean ×75):

| Policy | Factory must-stop: success / early DONE / never stopped / other | TestBench final / passed_at | TestBench: early DONE / passed then broke / out of steps |
|---|---|---|---|
| SFT-f | **108** / 52 / 7 / 13 | **69.3** / 77.3 | 16 / 6 / 1 |
| SFT-f + head 0.7 | 107 / 36 / 24 / 13 | 60.0 / 77.3 | 6 / 13 / 11 |
| SFT-f + head 0.9 | 95 / 23 / 49 / 13 | 50.7 / 81.3 | 1 / 23 / 13 |

(The SFT-f TestBench row is the rerun with the `<select>` fix below.)

**Result: negative.** The head moves the same trade-off as DAgger and the history text. Fewer
early DONEs, but missed stops grow faster: on TestBench the model keeps acting on a passed
flow and breaks it (passed then broke 6 → 13 → 23). A screen-level classifier on the frozen
readout can't tell "just finished" from "almost finished" well enough on the model's own
states. Every stop rule tried so far (DONE as a choice, DAgger, history v2, this head) sits on
one curve. Moving off it probably needs a signal the single screen doesn't carry: what the
task asked for checked against what changed (before/after comparison, the step memory), or a
head trained jointly on on-policy rollouts, not fitted afterwards.

**`<select>`.** A native select now lists its options (`Candidate.options`, shown in the
element line) and offers `type "<option>" into [i]` choices for its own options only (at most
12; ones named in the task first). Option texts no longer go into every text field's choices.
The oracle passes all 9 Expenses flows. Untrained SFT-f now uses the selects (`type "Expenses
only" into select "All"`), but often too early or on the wrong select: Expenses 4/9 → 5/9,
TestBench total unchanged at 69.3%. Select steps need training data (factory apps with native
selects in MiniWoBEnv, which doesn't read options yet).

## Local training on the RTX 5060, and the previous screen (2026-12-05, overnight)

**Setup.** QLoRA: `train_sft.py --load-in-4bit` (NF4 base, LoRA in bf16), batch 1 × grad-accum 16.
Every job runs inside `ops/local_job.sh`: a systemd scope with a RAM cap and no swap, under
`ops/gpu_watchdog.sh` (kills above 7.7 GB total GPU). One GPU job runs at a time.
- Speed: 10–11 s per batch-16 step (H100 bf16: 2.65 s). Peaks: 5.3–6.5 GB GPU, RAM ≥ 14 GB free.
- 750 steps take ~2.2 h. Local evals with 4 browsers: factory held-out ×5 must-stop ~6 min,
  TestBench clean ~4 min.
- Evals load the 4-bit base plus the unmerged adapter (`--load-in-4bit --adapter`), as trained.
  Scripts: `ops/overnight.sh`, `ops/overnight2.sh`, `ops/local_lib.sh`.

**Fidelity.** The same recipe as Modal's sft-i-history (history v2, h2 DAgger data, from
SFT-f). Val decide_acc at steps 250 / 500 / 750: local 90.7 / 92.3 / –, Modal 92.7 / 94.0 /
93.3. Live at step 750: factory must-stop 104 vs 109 of 180, TestBench 61.3 vs 62.7%. Local
training reproduces Modal within noise. But **4-bit inference hurts an existing bf16 model**:
plain SFT-f in 4-bit scores 84/180 on factory (bf16 108) and 57.3% on TestBench (bf16 69.3%).
Compare local runs only with local runs.

**Previous screen** (`--previous-screen`; `scripts/add_previous_screens.py`). The screen before
the last action is shown at half size before the current one ("Screen before your last
action:" / "Current screen:"). 85% of factory and DAgger records have one. Same recipe as the
control otherwise.

| Local model (4-bit unless noted) | Factory must-stop: success / early DONE / never stopped / other | TestBench pass | TestBench: early DONE / passed then broke / out of steps | passed_at |
|---|---|---|---|---|
| SFT-f (no adapter, history v1) | 84 / 65 / 18 / 13 | 43 (57.3%) | 18 / 8 / 6 | 51 |
| control, history v2, s750 | 104 / 43 / 25 / 8 | 46 (61.3%) | 17 / 4 / 8 | 50 |
| + previous screen, s750 | 101 / 46 / 24 / 9 | 48 (64.0%) | 11 / 6 / 10 | 54 |
| + previous screen, s1250 | 102 / 27 / 44 / 7 | 38 (50.7%) | 8 / 6 / 23 | 44 |
| + previous screen, s750, merged into bf16 | 112 / 40 / 19 / 9 | 41 (54.7%) | 17 / 8 / 9 | 49 |

**Result: no clear gain.** At step 750 the previous screen is within noise of the control
(factory −3, TestBench +2 of 75, early DONEs on TestBench 17 → 11). Training on to 1,250 steps
repeats the DAgger pattern: early DONEs fall and never-stopped rises (25 → 44), and TestBench
drops. Merging the 4-bit-trained adapter into bf16 helps factory (112) but not TestBench (41).
TestBench at n = 75 moves ±4 runs between equivalent models, so these differences are within
its noise.

**What this says.** Local QLoRA is a usable test bed (free, ~3 runs per night, matches Modal
within noise), but evaluate the result in the precision it was trained in. Stopping hasn't
moved under any input change so far (history text, previous screen) or stop rule (DAgger, the
head). Every variant trades early DONE against never stopping on one curve. TestBench needs more
flows, or several seeds per flow, before differences of a few runs mean anything.

## TestBench v1 (variants), speed checks and self-training rounds (2026-12-05)

**TestBench v1.** Flows can now list `variants` that rerun them with other values (`vars` +
`{{name}}`, `ddcu.bench.flows`): other names, amounts, rows, links or targets. Variant 0 renders
exactly as before, so old ids and results stay comparable (`--variants 1` gives the 75 original
runs). Clean runs: 75 → **287**, every one passed by the oracle. Bug runs pair with variant 0
only, since several variants deliberately avoid the page or value a bug lives on.
`scripts/compare_testbench.py` reports pass rates with a 95% bootstrap interval over flows
(variants of a flow are correlated), the failure split (early DONE / passed then broke / out of
steps / error) and a paired comparison with the first file.

On the old 75 runs the paired 95% interval of a model-vs-model difference is about ±12 points:
previous screen vs control +2.7% [−8.2, +14.9], 4-bit SFT-f vs control −4.0% [−14.1, +6.7].
None of the overnight differences were measurable.

**Speed checks (local QLoRA, RTX 5060).** Nothing found worth keeping:

| Change | Result |
|---|---|
| no gradient checkpointing | killed by the watchdog at 7.7 GB (needs ~6.7 GB alone) |
| micro-batch 2 × 8 instead of 1 × 16 | 13.4 s/step vs 10.0, and over 7 GB |
| data loading | waits 0.22 s of each 10 s step: not the bottleneck |
| batched decide readouts across browsers | 0.16 s/screen at batch 1, 0.30 at batch 4–8 (padding to the longest screen); compute-bound already |
| vision tower in bf16, LLM in 4-bit (SFT-f, factory must-stop) | 76/180 vs 84/180: the 4-bit loss is not in the vision tower |

So a 750-step local run stays at ~2.1 h, evals ~6 min (factory) and ~12 min (TestBench v1).

**Self-training (rejection sampling), `scripts/harvest_rft.py` + `ops/rft.sh`.** Every round,
the previous round's model plays the factory's train apps with the end deferred (must stop): one
greedy attempt per (app, seed), then sampled attempts (temperature 1) until two succeed or six
are spent. Its own successful episodes, DONE included, are added to the history-v2 recipe
(source `rft`) and a fresh QLoRA from SFT-f is trained to step 750. The control is round 0
(local-fidelity). Results below.

| Local model (4-bit, step 750) | Factory must-stop: success / early DONE / never stopped / other | TestBench v1 pass (287) | TestBench: early DONE / passed then broke / out of steps |
|---|---|---|---|
| control (local-fidelity, round 0) | 104 / 43 / 25 / 8 | 58.5% [47.2, 70.4] | 54 / 27 / 38 |
| round 1 (+ 5,383 own steps from SFT-f) | 94 / 40 / 36 / 10 | 57.5% [44.3, 70.3] | 39 / 42 / 41 |
| round 2 (+ 6,755 from round 1, DONE steps 3×) | 96 / 49 / 27 / 8 | 59.9% [49.4, 71.4] | 42 / 35 / 38 |
| round 3 (+ 6,466 from round 2, DONE steps 3×) | 106 / 57 / 10 / 7 | 56.4% [45.3, 67.6] | 48 / 43 / 34 |

**Harvest 1** (SFT-f, 216 train apps × 4 seeds, 72 min): greedy solved 604 of 864 seeds, any
attempt 672; 68 seeds were solved only by sampling. Failed attempts were mostly early DONEs
(930), then wrong ends (513); only 38 never stopped. 21 apps were never solved greedily.

**Round 1: no gain.** Paired on TestBench it won 25 runs and lost 28 (−1.0 points, [−9.1,
+7.7]). It moved along the same curve as every stop fix so far: fewer early DONEs (TestBench 54
→ 39) but more runs that never stop or pass and then break (factory 25 → 36, TestBench 27 → 42).
One likely cause: each kept episode has one DONE step and several other steps (775 of 5,383
were DONEs), so the new data mostly teaches the model to keep going. From round 2 on, DONE steps
have their own source (`rft-done`) and are weighted 3× (`RFT_DONE_WEIGHT`).

Round 1 ran under host limits (the machine is shared with other work): 4 cores, 6 GB RAM, the GPU allocator
at half the card, and a GPU guard (`GPU_GUARD=1` in `ops/local_lib.sh`) that stops training when
under 1.5 GB of GPU stays free and resumes it from the last checkpoint at 6 GB free. It fired once
(another project's burst), costing ~110 steps.

**Harvest 2** (round 1 model, seeds 600–603, 89 min): greedy solved 693 of 864 train seeds (SFT-f
604) and early DONEs fell from 930 to 463 failed attempts. That is on the train apps it learned
from, so it says little about new apps.

**Round 2: no clear gain either.** Paired with the control on TestBench: won 32, lost 28, +1.4
points [−6.2, +9.4]; factory 96 vs 104. Weighting DONE steps 3× brought never-stopped back down
(factory 36 → 27, TestBench passed-then-broke 42 → 35) but early DONEs rose again (40 → 49). The
same curve again. Lost time on the way: with the guard on and no GPU cap, the trainer's own 5.4 GB
left under 1.5 GB free and the guard stopped it 9 times before its first checkpoint; under the
half-card cap a long example then ran out of memory. Under the guard the trainer now gets ~53%
of the card, and a crashed trainer resumes from its last checkpoint (`ops/local_lib.sh`).

**Round 3 and the verdict.** Harvest 3 (round 2 model): greedy 667 of 864 train seeds, 79
rescued, 6,466 steps kept. Round 3: factory 106 (control 104) but with early DONEs up to 57 and
never-stopped down to 10; TestBench won 35, lost 41, −2.1 points [−10.9, +5.3]. Three rounds of
self-training moved the model along the early-DONE / never-stopped curve and never off it; no
round is distinguishable from the control on TestBench. Rejection sampling on the factory's
train apps does not fix stopping. The next attempt should change what the model can see or
compute (the step memory, the looped workspace), not the data mix.

## Diagnosis, step-memory probe and factory v2 (2026-12-06)

**Where the failures are.** Over the five local models (control, previous screen, RFT 1–3) on
factory held-out ×5:
- 57 of 180 episodes succeed for every model, and 136 succeed for at least one, so about 80
  episodes flip between near-equal models.
- 18 end in an early DONE for every model. Most are skill gaps: wrong actions on an unfamiliar
  widget, then DONE. In `cm-mail-keyboard-star`, for example, the model clicks rows instead of
  pressing Space, then clicks the page's Done button.
- Early DONEs are less sure (median P 0.83 vs 0.997 on correct stops). Thresholding on that is
  the completion-head trade-off again.

**Step-memory probe (negative).** Logistic probe for "complete", folds by app, on the
completion-head states (`data/completion`), only states whose previous step was also kept. The
previous step's readout hidden state adds nothing, so a memory of earlier decision states was
not built.

| Readout hidden states | DAgger states (619) AUROC | Oracle states (6,295) AUROC |
|---|---|---|
| current | 0.916 | 0.9996 |
| current + previous | 0.911 | 0.9995 |
| current + (current − previous) | 0.910 | 0.9996 |

**Factory v2.** 100 new apps (`hr-`, `ed-`, `hl-`, `dv-`, `fn-`; 5 Sonnet writers, all validated
on ≥ 5 seeds). The brief weighted the weak skills (drag, tabs, copy-paste, table, bulk select,
dialogs, keyboard) and multi-part tasks ending on a Submit that checks the whole state.
- The name hash holds out 19 of them (`ops/factory_v2_heldout.txt`), so the 36-app held-out set
  is unchanged.
- The other 81 give 10,309 oracle records (`data/factory/traces_v2_train_h2.jsonl`).
- `local-fv2` is the control recipe plus these records, under the same `factory` source.
  Local QLoRA, step 750, 4-bit eval (`runs/local/fv2.sh`).

| Model | Factory held-out (180): success / early DONE / never stopped | TestBench (287) | New held-out apps (95): success / early DONE / never stopped |
|---|---|---|---|
| control (local-fidelity) | 104 / 43 / 33 | 58.5% | 33 / 20 / 42 |
| factory v2 | 99 / 50 / 31 | 58.5% (won 36, lost 36; +0.0 [−8.9, +8.3]) | 38 / 23 / 34 (won 12, lost 7; +5.3 [−3.2, +14.7]) |

**Result: no gain on the original evals.** The weak skills on the 36 held-out apps didn't move
either (drag 2 → 1 of 10, tabs 16 → 15 of 50, copy-paste 14 → 15 of 25, keyboard 20 → 18 of 35).
On the new held-out apps, written by the same writers in the same style, factory v2 is ahead
but within noise. 37% more factory data from new apps doesn't transfer to unfamiliar app types
at this model size and recipe. Factory v1 (28 → 60%) was the jump from no factory data to some.

**Ops.**
- Loop training ran out of memory on the shared card at the 0.53 fraction. The context keys and
  values are now recomputed in backward (`ddcu.model.loop`, checkpoint).
- A CUDA OOM now redraws the step's batches instead of crashing (`sft.py`, `oom_skipped` in
  the train rows).
- Trainers run at `DDCU_GPU_FRACTION=0.48` with START_FREE_MB 5800: the desktop now holds about
  2 GB, and at least 1.5 GB must stay free.
- `run_testbench.py` has `--loop-k/--loop-halt`, and `local_lib.sh` has `FACTORY_POLICY`.

## Reasoning loop (ECHO workspace), local QLoRA (2026-12-07)

The control recipe plus the pilot's loop flags (block 16–21, K ~ U{1..6}, deep supervision,
hinge 0.5), local QLoRA to step 750 (`runs/local/loop_train.sh`, `loop_eval.sh`).
- It ran at GPU fraction 0.56. At 0.48 most loop batches ran out of memory. At 0.56, 236 of
  12,000 micro-batch draws (2%) were redrawn after an OOM, which tilts the data slightly
  toward shorter examples.
- Val decide accuracy was flat in K at every check: step 300 k1 90.7 / k6 91.0; step 450
  91.0 / 90.3; step 600 92.0 / 92.7.

| Model (local, 4-bit) | Factory held-out (180): success / early DONE / never stopped | TestBench (287) | vs control (paired) | Step latency (factory, mean) |
|---|---|---|---|---|
| control (local-fidelity) | 104 / 43 / 33 | 58.5% | – | ~0.2 s |
| loop K = 6 | 94 / 30 / 56 | 48.8% | won 13, lost 41; −9.8 [−16.7, −2.1] | 0.57 s |
| loop, stability halt (mean K 3.6) | 96 / 31 / 53 | 48.4% | won 13, lost 42; −10.1 [−17.2, −2.6] | 0.45 s |
| same adapter, plain decide (K = 1) | 99 / 35 / 46 | 51.9% | won 17, lost 36; −6.6 [−13.9, +0.7] | ~0.2 s |

**Result: negative, the first significant loss on TestBench.** The loop cuts early DONEs
(43 → 30) but never-stopped grows more (33 → 56). On TestBench the loss is out-of-steps
(38 → 65). The plain readout of the same adapter is also worse, so loop training hurt the
base decisions too. The extra iterations then add a further −3 points and 2–3× the latency.
The loop path is dropped for now. More compute per decision doesn't help this model; its
errors come from what it knows, not from how long it thinks.

## Weight precision at evaluation, local 8-bit (2026-12-07)

The bf16 Modal eval of SFT-f (no adapter) beat every local 4-bit run on TestBench, so the same
model was loaded three ways (`--load-in-8bit` is new in `run_baseline.py` / `run_testbench.py`;
bf16 itself leaves under the 1.5 GB of GPU headroom the shared machine needs). TestBench v1,
237 verifiable runs:

| SFT-f, no adapter | TestBench | vs NF4 (paired) |
|---|---|---|
| NF4 (local) | 60.3% | – |
| LLM.int8 (local) | 64.6% | +4.2 [−6.0, +15.0] |
| bf16 (Modal L4) | 67.1% | +6.8 [−4.9, +16.7] |

On the 62-run v0 subset the bf16 gap was +12.9 [+1.7, +23.6]; on all variants it is a trend, not
a result. The local control adapter (trained on NF4) does not move to an int8 base: factory
150/275 vs 137 (+4.7 [−1.1, +10.2]) but TestBench 51.1% vs 56.5% (−5.5 [−10.3, −1.2]). An
adapter fits the quantization error of the base it was trained on, so higher-precision
evaluation needs higher-precision training.
