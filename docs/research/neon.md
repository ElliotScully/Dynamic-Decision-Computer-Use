# Predictive Recurrent Workspace (PRW): A Unified Latent-Compute Architecture for Fast Computer Use & Autonomous UI Bug Testing

> **Core thesis:** Deciding, multi-step planning, candidate verification, active visual zoom, and post-action UI bug detection are not five separate models — they are **one predictive-coding inference loop** minimizing expected-outcome free energy inside a shared latent workspace on top of a single cached pass of `Qwen3-VL-2B`.

---

## Executive Summary

The repo's existing results (`docs/results.md`) isolate four sharp facts about 2B computer-use agents:
1. **Perception is not the main bottleneck:** `SFT-d` already hits 86.3% on ScreenSpot-v2 (matching UI-TARS-2B) and 81.1% on seen MiniWoB tasks in **0.10–0.12 s/step** on the local RTX 5060.
2. **Text Chain-of-Thought fails at 2B:** Local reasoning is slower by ~30× (~3.7 s/ep, ~27 ms/token) *and* less accurate than one-pass decide (43% vs. 47% held-out; RL drove $p(\text{reason}) \to 0.003$).
3. **Structured planning + candidate disambiguation unlock huge gains:** Adding lazy subgoals from `Qwen3.8-27B` jumped held-out MiniWoB from **46% → 72%** (31/38 vs. Haiku 5.5's 32/38) *even though the 2B actor was never trained on subgoals and frequently ignored them*. Meanwhile, 87/99 Mind2Web ranked errors are **lookalike-element mix-ups** ("Last Name" vs. "First Name").
4. **Single-pass softmax confidence is blind OOD:** `SFT-d` is calibrated in-distribution (ECE 0.011) but confidently wrong on unseen tasks (leaving ~10 pp on the table in cascades), and naive pixel-diff or text-expectation checks cause massive false replans (e.g., after `Ctrl+C` or benign UI updates).

**Predictive Recurrent Workspace (PRW)** resolves all four simultaneously with **zero runtime external models**:
- **One backbone prefill per step:** `Qwen3-VL-2B` (initialized from `checkpoints/merged/sft-d`) runs *once* per step over delta-encoded, surprise-aware pruned visual tokens (`DeltaEncoder` + S1 `TokenScorer`) plus 12 compact latent workspace/plan tokens.
- **Latent iterative compute in a 6-layer Recurrent Tail:** Instead of emitting text tokens (~27 ms/tok), hard steps loop **12 latent workspace tokens** through **Qwen3-VL-2B's own top 6 layers (Layers 22–27)** equipped with a zero-initialized **Loop-LoRA ($r=16$)** and Huginn-style anchor re-injection, attending to the cached prefix KV. One full latent reasoning iteration takes **~5–6 ms on RTX 5060 (~1 ms on H100)** — *5× faster than generating a single text token*.
- **Action-conditioned heteroscedastic latent world model inside the loop:** On every iteration, the workspace imagines the latent outcomes of the top-$B$ ($B=4$) competing actions in parallel, scores them against the persistent latent plan, and feeds those imagined futures back into the loop. Disagreement between the intuitive policy and world-model lookahead creates an **epistemic uncertainty signal** that fixes OOD overconfidence and drives **PonderNet adaptive halting**.
- **Active Foveal Zoom on lookalikes & surprises:** When top-2 candidates remain close after loop $k=1$ (or when a localized screen surprise spikes), the loop crops ~32 high-res visual tokens around those exact regions through the already-loaded ViT + Layers 0–21 (~25 ms on RTX 5060) and appends them to the cached KV bank before loop $k=2$.
- **Persistent cross-step latent planning + unified UI bug verdict:** Four continuous **Plan Registers** $P_t \in \mathbb{R}^{4 \times 2048}$ and a **precision-weighted spatial expected-next-state** $(\hat{\mu}_{t+1}, \hat{\sigma}^2_{t+1})$ carry over from step $t \to t+1$. Precision-weighted predictive-coding surprise $\xi_{t+1}$ suppresses early halting, focuses zoom on the anomalous region, and outputs a 4-way verdict (`EXPECTED_OK`, `BENIGN_SURPRISE`, `AGENT_ERROR`, `UI_BUG`) from the exact same verification slot. Only when `UI_BUG` is confirmed (<2% of steps) does the same backbone decode a reproducible ~100-token JSON bug report.

---

## 1. Architecture: Predictive Recurrent Workspace (PRW)

### 1.1 Module Inventory & Parameter Budget

Starting from `checkpoints/merged/sft-d` (`Qwen3-VL-2B-Instruct`, 28 LLM layers, $D=2048$, 16Q/8KV heads × 128, $d_{\text{ff}}=6144$, ~2.07B params / ~4.3 GB bf16):

| Module | Role | Exact Structure | New Params | bf16 VRAM |
|---|---|---|---:|---:|
| **Backbone + Delta/S1 Front-End** | Single-pass perception & prefix KV | Frozen ViT (`DeltaEncoder`) + S1 `TokenScorer` (with surprise bias) + `Qwen3-VL-2B` Layers 0–27 + Prefix LoRA ($r=16$) | ~18.4M (LoRA, mergeable) | 0 MB (merged) |
| **Loop-LoRA (Recurrent Tail)** | Iterative latent reasoning on Layers 22–27 | LoRA ($r=16$, `q,k,v,o,gate,up,down`) active **only** for $k \ge 1$ + sinusoidal step emb + gated anchor injection $\alpha_k \in \mathbb{R}^D$ | ~4.2M | ~8.4 MB |
| **Workspace & Plan Bank** | Persistent plan + inner-loop scratchpad | Learned initial embeddings for $M=12$ workspace slots + initial $P_0 \in \mathbb{R}^{4 \times D}$ + Surprise projector $\mathbb{R}^{2D+4} \to \mathbb{R}^D$ | ~8.5M | ~17.0 MB |
| **Unified Action & Span Readout** | Candidate / pixel / typing selection | Bilinear Candidate Scorer ($D \to 256$), upgraded S2 `BoxHead` ($D \to 256$), Task Span-Pointer ($D \to 256$, start/end) | ~3.1M | ~6.2 MB |
| **Heteroscedastic Latent World Model** | Lookahead + expected-next-screen $(\hat{z}, \hat{\mu}, \hat{\sigma}^2)$ | Global residual MLP ($2D + d_a \to 1024 \to 2D$) + Spatial cross-attention delta predictor ($d_v = 256$) predicting per-token $(\hat{\mu}_j, \log \hat{\sigma}^2_j)$ + Goal-Energy critic $E_{\text{goal}}(\hat{z}, P)$ | ~11.2M | ~22.4 MB |
| **Equilibrium Halt & Bug Verdict Head** | Adaptive halting + 4-way outcome verdict | 2-layer MLP over $[w_{\text{ver}}^{(k)},\, H(q^{(k)}),\, D_{\text{KL}}^{(k)},\, d_{\text{epist}}^{(k)},\, \xi^{\text{glob}},\, \max \xi_j]$ → $(\lambda_k \in (0,1),\, \text{verdict} \in \Delta^4)$ | ~1.1M | ~2.2 MB |
| **Aux Subgoal Decoder (Train-Only)** | Distills `Qwen3.8-27B` plans into $P_t$ | Reuses backbone's tied `lm_head` conditioned on $P_t$; **dropped at inference** | 0M | 0 MB |
| **Total Overhead at Inference** | | | **~28.1M (+1.3%)** | **~56 MB** |

Total inference footprint in bf16: **~4.36 GB weights + ~0.22 GB KV cache (at 1500 tok) ≈ 4.6 GB VRAM** — fitting comfortably inside the 8 GB RTX 5060 with >3 GB headroom.

---

### 1.2 End-to-End Tensor Flow

```text
Step t-1 carries 40 KB of persistent state:
  • Plan registers:          P_{t-1} ∈ R^{4 × D}
  • Expected screen latent:  (ẑ_t ∈ R^D, μ̂_t ∈ R^{N_v × d_v}, log σ̂²_t ∈ R^{N_v})
                                              │
Screenshot I_t ──► DeltaEncoder (frozen ViT) ──► V_t ∈ R^{N_v × D}, Δv_t = std(V_t) - std(V_{t-1})
                                              │
         ┌────────────────────────────────────┴─────────────────────────────────────┐
         ▼ (Predictive-Coding Surprise, <0.5 ms)                                    │
  Spatial surprise: ξ_{t,j} = ||Δv_{t,j} - μ̂_{t,j}||² / (σ̂²_{t,j} + ε)              │
  Global surprise:  ξ_t^glob = ||Δz_t - ẑ_t||² / (σ̂²_glob + ε)                      │
  Surprise token:   u_t = Proj([Δz_t - ẑ_t, pool_ξ(V_t), log(1+ξ^glob), max ξ_j])   │
         │                                                                          │
         ▼ (Surprise-Biased S1 TokenScorer: never prunes surprising regions!)       │
  Ṽ_t ∈ R^{N'_v × D}  (N'_v ≈ 1/3 N_v, original M-RoPE ids preserved)               │
         │                                                                          │
         ▼ (SINGLE Backbone Prefill: Layers 0–27, Loop-LoRA OFF, k = 0)             │
  Input sequence: [ Ṽ_t  |  P_{t-1} (4)  |  u_t (1)  |  Task + History + Cands  |  W^{(0)} (12) ]
         │
         ├──► Cache Prefix KV for Layers 0–21 (for optional Foveal Zoom) & Layers 22–27 (for Loop)
         ├──► Extract Candidate Embeddings C_t ∈ R^{|A_t| × D} at label token positions ("A:", "B:", ...)
         └──► Read Initial Workspace State Z^{(0)} ∈ R^{12 × D}
                = [ g^{(0)} (4 plan) | h_act^{(0)} (2 action) | h_hyp^{(0)} (4 lookahead) | h_ver^{(0)} (2 verify/halt) ]

═══════════════════════ UNIFIED LATENT REFINEMENT LOOP (k = 0, 1, ..., K_max) ═══════════════════════
  1. Policy + Lookahead Action Scoring:
       • Policy logits:     ℓ_pol^{(k)}(a_i) = ⟨φ_q(h_act^{(k)}), φ_k(c_i)⟩ / √d_k   (or BoxHead over Ṽ_t)
       • Top-B (B=4) candidates → parallel Latent World Model rollouts:
                            (ẑ_{t+1}(a_b), μ̂_{t+1}(a_b), σ̂²_{t+1}(a_b)) = WM(s_t, g^{(k)}, c_{a_b})
       • Goal-energy score: ℓ_wm^{(k)}(a_b)  = -E_goal(ẑ_{t+1}(a_b), g^{(k)})
       • Combined belief:   q^{(k)} = softmax((ℓ_pol^{(k)} + β · ℓ_wm^{(k)} + γ_exp · Novelty) / T)
       • Epistemic gap:     d_epist^{(k)} = D_JS(softmax(ℓ_pol^{(k)}) || softmax(ℓ_wm^{(k)}))

  2. Halt & Verdict Evaluation (PonderNet):
       • (λ_k, verdict^{(k)}) = HaltVerdictHead(h_ver^{(k)}, H(q^{(k)}), D_KL(q^{(k)}||q^{(k-1)}), d_epist^{(k)}, ξ_t)
       • If cum_halt_prob ≥ 1 - ε_halt  (or k == K_max):  BREAK at k* = k!

  3. Conditional Active Foveal Zoom (fires at most once, at k = 1, only if ambiguous or high surprise):
       • Trigger: (margin(q^{(1)}) < τ_m  AND  top-2 bboxes distinct)  OR  (max_j ξ_{t,j} > τ_surp)
       • Crop up to 2 tight 128×128 regions (≤32 visual tokens) → frozen ViT → Layers 0–21 (attending
         to cached prefix KV) → append 32 crisp high-res KVs to Layers 22–27 KV cache!

  4. Recurrent Tail Update (k → k+1, ~5 ms on RTX 5060 / ~1 ms on H100):
       • Inject top-4 imagined future latents ẑ_{t+1}(a_b) into hypothesis slots h_hyp^{(k)}
       • Huginn anchor injection:  Z̃^{(k)} = RMSNorm(Z^{(k)} + α_k ⊙ Z^{(0)} + emb(k))
       • Run ONLY the 12 tokens Z̃^{(k)} through Qwen3-VL Layers 22–27 (Loop-LoRA ON),
         with bidirectional attention over the 12 tokens and causal cross-attention to cached Prefix (+Foveal) KV!
       • Output: Z^{(k+1)} ∈ R^{12 × D}
═════════════════════════════════════════════════════════════════════════════════════════════════════

Outputs at k*:
  1. Action a_t = argmax q^{(k*)}  (+ BoxHead offset if pixel mode; + Task Span-Pointer if TYPE/SELECT)
  2. Persistent State for Step t+1:  P_t = g^{(k*)},  and chosen action's (ẑ_{t+1}(a_t), μ̂_{t+1}(a_t), σ̂²_{t+1}(a_t))
  3. Outcome / Bug Verdict for Step t-1 → t:  verdict^{(k*)} ∈ {EXPECTED_OK, BENIGN_SURPRISE, AGENT_ERROR, UI_BUG}
  4. On-demand Bug Report (ONLY if P(UI_BUG) > τ_bug): same backbone decodes ~100-tok JSON report
     conditioned on (task, replay history, before/after screens, argmax_j ξ_{t,j} bbox, decoded P_{t-1} expectation).
```

### 1.3 Why Every Piece Lives Inside *One* Mechanism

1. **Where the iteration happens (and why Layers 22–27, not a tiny separate head or full 28-layer loop):**
   - Looping all 28 layers over the full sequence costs $K \times 0.35\text{ s}$ (far too slow).
   - Looping a fresh 30M-param module trained from scratch on ~15k trajectories lacks pretrained semantic knowledge (synonyms in `click-checkboxes-soft`, numeric order in `drag-sort-numbers`, web conventions in unseen Mind2Web domains).
   - Looping **only the 12 workspace tokens through Qwen3-VL-2B's own top 6 layers (Layers 22–27, 302M pretrained params)** with a zero-init Loop-LoRA gives **full 2B pretrained semantics** while touching only 604 MB of weights per step (~5 ms on RTX 5060, ~1 ms on H100).
   - Positions of the 12 workspace tokens stay fixed at `[L_pre, ..., L_pre + 11]` across every loop iteration $k$ (matching the exact M-RoPE regime seen during pretraining), while prefix KVs in Layers 22–27 remain completely read-only and invariant across iterations.
   - Re-injecting the $k=0$ anchor $Z^{(0)}$ (Huginn-style) guarantees non-collapse even when unrolled beyond training depth (e.g., trained at $K_{\text{train}}=4$, run at $K_{\max}=8$ on hard test screens).

2. **How halting & compute scaling work (fixing OOD overconfidence):**
   - At each step $k$, `HaltVerdictHead` outputs a conditional halting probability $\lambda_k \in (0, 1)$, inducing the PonderNet geometric distribution $p_k = \lambda_k \prod_{j < k}(1 - \lambda_j)$ (with remainder $p_{K_{\max}} = \prod_{j < K_{\max}}(1 - \lambda_j)$).
   - Crucially, the halt head receives **epistemic policy–world-model disagreement** $d_{\text{epist}}^{(k)} = D_{\text{JS}}(q_{\text{pol}}^{(k)} \| q_{\text{wm}}^{(k)})$ and **predictive-coding surprise** $\xi_t$.
   - Why this fixes OOD overconfidence: On an unseen task, a memorized shortcut produces confident policy logits ($H(q_{\text{pol}}^{(0)})$ low), *but* the world-model lookahead predicts that action will not reduce goal energy $E_{\text{goal}}(\hat{z}_{t+1}, P_{t-1})$ — spiking $d_{\text{epist}}^{(0)}$, blocking early halt, and forcing latent deliberation (+ zoom if candidates compete).
   - **Zero-retraining compute knob:** At inference, scaling the geometric halting threshold $\tau_{\text{halt}}$ (or shifting the halt logit by $\Delta b$) smoothly trades latency vs. depth on the fly (e.g., fast QA crawl vs. deep bug confirmation).

3. **How planning state persists across steps (replacing external `Qwen3.8-27B` subgoals):**
   - `P_t = g^{(k*)} ∈ R^{4 × 2048}` persists across steps $t \to t+1$ as 4 soft prefix tokens (analogous to soft memory registers / Coconut continuous thoughts, but persistent *across* environment turns rather than within a single prompt).
   - It encodes both **multi-step subgoal progress** ("dragging item 3 of 5", "2 of 3 matching checkboxes checked") and **non-visual state** ("source text already copied via `Ctrl+C`").
   - Because `P_t` is updated *inside* the recurrent loop whenever surprise $\xi_t$ occurs (`BENIGN_SURPRISE` or `AGENT_ERROR`), **replanning is just extra iterations of the exact same loop** — no separate planner model, no JSON parsing failures, and no actor ignoring text subgoals it wasn't trained on!

4. **How UI bug verdicts & exploration fall out of the same world model:**
   - **Heteroscedastic predictive coding defeats benign noise:** Rather than raw pixel equality (which broke on `Ctrl+C` in `docs/results.md`) or uncalibrated MSE (which triggers on clocks/ads/feeds), the world model predicts **both** the expected visual token change $\hat{\mu}_{t+1,j}$ **and** per-token aleatoric variance $\hat{\sigma}^2_{t+1,j}$.
     - After `Ctrl+C`, the world model predicts $\hat{\mu} \approx 0$ with low variance → zero actual screen change produces $\xi \approx 0$ → `EXPECTED_OK`!
     - On a dynamic news feed or ticking clock, the world model learns high $\hat{\sigma}^2_{t+1,j}$ → unexpected text change produces low precision-weighted surprise → `EXPECTED_OK` / `BENIGN_SURPRISE`.
     - On a dead Submit button, broken input field, silent revert, or HTTP 500 error banner, the world model predicts a high-precision transition ($\hat{\mu} \neq 0$, low $\hat{\sigma}^2$) that fails to happen (or high-precision unchanged region suddenly shows an error banner) → sharp spatial spike in $\xi_{t+1,j}$ → `S1 TokenScorer` locks onto the anomalous tokens → `Active Foveal Zoom` inspects the exact bounding box $\arg\max_j \xi_{t+1,j}$ → `HaltVerdictHead` distinguishes `AGENT_ERROR` (e.g., clicked a non-interactive label) from `UI_BUG` (valid action violated UI physics).
   - **Two-step confirmation protocol for reproducible QA reports:** When $P(\text{UI\_BUG}) \in [0.4, 0.85]$, the plan register $P_{t+1}$ naturally triggers a 1-step verification probe (e.g., retry click or focus check). Once confirmed ($P(\text{UI\_BUG}) > \tau_{\text{bug}}$), the same backbone generates a concise structured JSON report: `{severity, category, expected_behavior, actual_behavior, surprise_bbox, repro_steps}`.
   - **Unified Exploration Mode:** Adding $+\gamma_{\text{exp}} \cdot \text{Novelty}(\hat{z}_{t+1}(a))$ (measured via MC-dropout variance / k-NN distance in latent screen space over the current session) turns the exact same policy into a curiosity-driven UI tester without changing any weights.

5. **Fixing the Mind2Web value leak & supporting no-a11y apps:**
   - For `TYPE`/`SELECT` actions, a lightweight **Task Span-Pointer Head** (start/end bilinear pointers over task text hidden states, <1M params) copies verbatim values directly from the user task without ever leaking gold choices at train/test time (covering 75–88% of Mind2Web TYPE/SELECT steps per `docs/results.md`), falling back to a 4-token LM decode only when a `<generate_value>` flag fires (e.g., QA fuzz inputs or formatted dates).
   - For raw pixel apps (desktop/mobile/canvas without a11y trees), `h_act^{(k)}` drives the existing S2 `BoxHead` pointer + offset directly over visual tokens $\tilde{V}_t$, and Active Foveal Zoom crops around the top-2 `BoxHead` spatial peaks — upgrading one-pass `BoxHead` from its 77% ScreenSpot-v2 ceiling toward >90%.

---

## 2. Training Recipe & Budget Plan

### 2.1 License-Compliant Data Sources

Strict rule: **Zero outputs from Claude, GPT, Gemini, or Liquid d1.** Every label comes from permissively licensed open models (`Qwen3.8-27B`, Apache-2.0), public datasets, or programmatic environment instrumentation:

| Dataset / Source | License / Provenance | Volume | What It Supervises |
|---|---|---:|---|
| **Existing MiniWoB v2 traces** (`data/teacher/`) | `Qwen3.8-27B` (Apache-2.0) | 3.4k steps (74 train tasks; 20 held-out strictly excluded) | Base decide + multi-step action sequences |
| **New Subgoal-Annotated Traces** (`Qwen3.8-27B` via OpenRouter) | Apache-2.0 (~$0.0005/step) | 5k MiniWoB train steps + 3k Mind2Web train steps (w/ MiniLM top-30 hard negatives) | Training-only subgoal decoder on $P_t$, `do`/`expect` semantics, lookalike contrast |
| **Programmatic UI Fault-Injection Counterfactuals** (local MiniWoB + Playwright TodoMVC/open web apps) | 100% programmatic (local JS/CSS mutation harness) | 20k transitions (10k clean + 10k counterfactual buggy across 6 fault families + benign dynamic distractors) | Heteroscedastic spatial WM $(\hat{\mu}, \hat{\sigma}^2)$, exact spatial surprise localization, 4-way bug verdict (`EXPECTED_OK` / `BENIGN_SURPRISE` / `AGENT_ERROR` / `UI_BUG`) |
| **Self-Rollout Agent-Error Harvest** (local `SFT-d` rollouts on 74 train tasks) | Self-generated | 5k failed/suboptimal transitions | Separating `AGENT_ERROR` from `UI_BUG` (preventing false-positive bug reports) |
| **Existing Mind2Web train + OS-Atlas grounding replay** (`data/mind2web/`, `data/replay/`) | Public academic / Apache-2.0 | 7.7k Mind2Web steps (re-ranked w/ `checkpoints/ranker/minilm-m2w` hard negatives, **no gold-value leak**) + OS-Atlas replay | Real-web generalization, lookalike zoom, Task Span-Pointer, retaining ≥86% ScreenSpot-v2 |
| **Structured Bug-Report JSON Traces** (`Qwen3.8-27B` given injected bug metadata + before/after screens) | Apache-2.0 | 1k examples | On-demand JSON bug-report generation (only when `UI_BUG` triggers) |

**The 6 Programmatic UI Fault Families (injected via Playwright/Chrome DOM hook on local apps):**
1. *Dead control / silent no-op* (`e.preventDefault(); e.stopImmediatePropagation()`).
2. *Wrong target / state corruption* (typing/clicking mutates a sibling input/checkbox or wipes value).
3. *Silent revert* (valid state change reverts after 100 ms).
4. *Error / crash banner* (renders HTTP 500 toast, JS exception overlay, or empty broken container).
5. *Visual layout corruption* (CSS clipping `overflow: hidden`, z-index invisible blocker, overlapping text).
6. *Broken navigation* (link/tab routes to 404 or unrelated view).

Plus **benign stochastic distractors** (ticking clock, rotating toast/banner text, subtle reflow) labeled `BENIGN_SURPRISE` so $\hat{\sigma}^2$ learns to ignore harmless UI dynamism.

### 2.2 Training Objectives (One Joint Loss)

For a minibatch of $L_{\text{seq}}$-step sub-trajectories ($L_{\text{seq}} = 2\text{–}3$ consecutive transitions) unrolled for $K_{\text{train}} = 4$ inner iterations:

$$\mathcal{L} = \mathcal{L}_{\text{Ponder-Act}} + \lambda_{\text{wm}} \mathcal{L}_{\text{WM-Het}} + \lambda_{\text{plan}} \mathcal{L}_{\text{Subgoal}} + \lambda_{\text{ver}} \mathcal{L}_{\text{Verdict}} + \lambda_{\text{span}} \mathcal{L}_{\text{Span}} + \lambda_{\text{halt}} \mathcal{L}_{\text{KL-Ponder}}$$

1. **PonderNet Deep-Supervised Action Loss ($\mathcal{L}_{\text{Ponder-Act}}$):**
   $$\mathcal{L}_{\text{Ponder-Act}} = \sum_{k=0}^{K_{\text{train}}} \left( p_k + \frac{0.25}{K_{\text{train}}+1} \right) \Big[ \text{CE}\big(q^{(k)},\, a^*\big) + 0.5 \cdot \text{CE}\big(q_{\text{wm}}^{(k)},\, a^*\big) \Big]$$
   The uniform $0.25/(K+1)$ floor prevents dead late iterations early in training; the $q_{\text{wm}}^{(k)}$ term forces the world-model lookahead energy $E_{\text{goal}}$ to rank the true action above hard negatives on its own.
2. **Heteroscedastic Spatial + Global World-Model NLL ($\mathcal{L}_{\text{WM-Het}}$):**
   $$\mathcal{L}_{\text{WM-Het}} = \frac{1}{2 N_v} \sum_{j=1}^{N_v} \left( \frac{\|\Delta v_{t+1,j} - \hat{\mu}_{t+1,j}\|_2^2}{\hat{\sigma}_{t+1,j}^2} + \log \hat{\sigma}_{t+1,j}^2 \right) + \frac{1}{2} \left( \frac{\|\Delta z_{t+1} - \hat{z}_{t+1}\|_2^2}{\hat{\sigma}_{\text{glob}}^2} + \log \hat{\sigma}_{\text{glob}}^2 \right)$$
   Computed **only on clean transitions** (`EXPECTED_OK` + `BENIGN_SURPRISE`) so the world model represents *how working UIs behave*. On counterfactual `UI_BUG` transitions, an auxiliary **hinge margin loss** pushes $\max_{j \in \text{bug\_bbox}} \xi_{t+1,j} > m_{\text{bug}}$ while keeping background tokens low.
3. **Training-Only Subgoal Distillation ($\mathcal{L}_{\text{Subgoal}}$):**
   Standard next-token cross-entropy predicting the `Qwen3.8-27B` concise subgoal string (`"Do: <do> | Expect: <expect>"`, ~20 tokens) conditioned on the 4 Plan Registers $P_t$. Backpropagated through $P_t$ into the Recurrent Tail, and **dropped completely at inference**.
4. **4-Way Verdict + Calibration Loss ($\mathcal{L}_{\text{Verdict}}$):**
   Class-balanced focal cross-entropy + Brier score over `{EXPECTED_OK, BENIGN_SURPRISE, AGENT_ERROR, UI_BUG}` at the halted step.
5. **PonderNet Geometric Prior ($\mathcal{L}_{\text{KL-Ponder}}$):**
   $D_{\text{KL}}\big(p_0..p_K \,\|\, \text{Geom}(\lambda_{\text{prior}})\big)$ with $\lambda_{\text{prior}} = 0.5$ (mean ~2 steps during training; annealed to $\lambda_{\text{prior}} = 0.65$ in RL so easy steps collapse to $k=0$).
6. **Online GRPO RL in Latent Space (Stage 3):**
   Run GRPO over groups of 8 episodes on Modal A10 (reusing `src/ddcu/train/` RL infra) with mixed clean (85%) and fault-injected (15%) MiniWoB episodes:
   $$R(\tau) = R_{\text{task}}(\tau) + 0.5 \cdot F_{1,\text{bug}}(\tau) - 0.015 \cdot \bar{k}(\tau) - 0.02 \cdot \bar{z}_{\text{zoom}}(\tau)$$
   where $\bar{k}$ is average latent loop count and $\bar{z}_{\text{zoom}}$ is fraction of steps invoking Active Foveal Zoom.

### 2.3 Checkpoint Staging & Dollar Budget ($55 Modal Credit)

We start directly from existing checkpoints on disk: `checkpoints/merged/sft-d` (backbone), `checkpoints/s1/s1-sft-a` (`TokenScorer`), `checkpoints/s2/s2-c/heads.pt` (`BoxHead` + `WorldModelHead` warm-start), and `checkpoints/ranker/minilm-m2w`.

Pricing uses the repo's measured Modal rates (`docs/results.md`: H100 = **$4.67/h**, A10 RL = **$0.13/update**, OpenRouter `Qwen3.8-27B` = **$0.0005/step**).

| Stage | Goal & Modules Trained | Hardware & Time | Modal Cost | External API |
|---|---|---|---:|---:|
| **Prep** | Programmatic fault-injection harvest (20k local transitions) + Mind2Web hard-negative re-ranking + `Qwen3.8-27B` subgoal/bug-report labels (9k steps) | Local RTX 5060 (~1 h) + OpenRouter | **$0.00** | ~$4.50* |
| **Stage 0 (Go/No-Go)** | **Core PRW Proof-of-Concept:** Loop-LoRA on Layers 22–27 + 12 Workspace slots + global WM lookahead + PonderNet halt + Plan Registers $P_t$ (MiniWoB + 2k subgoals, 1,500 steps) | Modal H100, ~1.0 h | **$4.70** | (incl. above) |
| **Stage 1** | **Predictive World Model & Bug Verdict:** Heteroscedastic spatial+global WM, counterfactual fault-injection contrast, 4-way verdict head, surprise-biased S1 `TokenScorer` (3,000 steps) | Modal H100, ~2.2 h | **$10.30** | $0 |
| **Stage 2** | **Full Unified PRW:** 2–3-step trajectory BPTT on $P_t$, Active Foveal Zoom, Mind2Web ranker hard negatives + Task Span-Pointer (leak-free), OS-Atlas grounding replay, JSON bug-report head (4,500 steps) | Modal H100, ~3.4 h | **$15.90** | $0 |
| **Stage 3** | **Latent-Compute GRPO RL:** Adaptive halting + zoom + bug-confirmation policy on 74 MiniWoB train tasks (85% clean / 15% fault-injected, 100 updates) | Modal A10, ~10 h ($0.13/upd) | **$13.00** | $0 |
| **Reserve** | Reruns, ablations ($K$ scaling, halt calibration, foveal zoom ablation) | Modal H100/A10 | **$11.10** | $0 |
| **TOTAL** | **Full end-to-end PRW prototype trained & verified** | **~6.6 H100-h + ~10 A10-h** | **$55.00** | **~$4.50*** |

*\*If strictly zero external API spend is desired, running `Qwen3.8-27B` (FP8/AWQ) offline on Modal H100 for 9k short subgoal completions takes ~1.1 h (~$5.15), covered inside the $11.10 reserve.*

### 2.4 What Fits in $55 vs. What Requires Additional Budget

- **Fits in $55:**
  - Complete PRW model on `Qwen3-VL-2B`, matching or beating `d1.3-ultra` (67%) and approaching `Haiku 5.5` (~80%+) on held-out MiniWoB purely locally at ~0.10 s median latency.
  - Leak-free Mind2Web ranked-candidate jump from 58/48/49% → **~68–73% step SR** via hard-negative training + lookalike contrast + Active Foveal Zoom.
  - Verified UI bug detection (F1, precision, localization IoU) on held-out fault-injected MiniWoB + local Playwright web apps, plus reproducible JSON bug reports.
- **Needs additional budget beyond $55:**
  1. **Multi-app real-world QA & OSWorld/WebArena transfer (+$150–300 Modal, ~40 H100-h + ~$40 open teacher):** Collecting multi-step trajectories and real DOM/desktop fault injections across 50+ open-source web/desktop/mobile apps (AndroidControl, OSWorld, WebArena-lite) so the world model's $\hat{\sigma}^2$ generalizes cleanly to arbitrary production SaaS UIs and mobile gestures.
  2. **Closing ScreenSpot-v2 grounding from ~86% → 93%+ UI-Venus-1.5 parity (+$150–250 Modal):** Scaling pixel-pointer + foveal zoom mid-training on full OS-Atlas + UGround + Aria-UI corpora.
  3. **Backbone upgrade to 4B (e.g., `Qwen3-VL-4B`, INT4/FP8 on 8 GB RTX 5060) (+$100–200 Modal):** Only if 2B's world-knowledge ceiling caps real-web/desktop unseen task success below Claude Haiku 5.5 after latent recurrence saturates.

---

## 3. Smallest Go/No-Go Experiment (≤ $10)

Before investing in fault injection, foveal zoom, or RL, we test the **single riskiest scientific hypothesis**: *Does iterative latent computation in the 6-layer Recurrent Tail + persistent latent Plan Registers $P_t$ + world-model lookahead transfer to **unseen** GUI tasks where 2B SFT, text-CoT, and RL all stalled at 46–49%?*

### 3.1 Exact Scope (Stage 0)
- **Start checkpoint:** `checkpoints/merged/sft-d` + warm-started global `WorldModelHead` from `checkpoints/s2/s2-c/heads.pt`.
- **Add only 4 minimal components (~250 lines of PyTorch):**
  1. Loop-LoRA ($r=16$) on `Qwen3-VL-2B` Layers 22–27 with zero-init $B$ matrices + Huginn anchor injection.
  2. 12 Workspace slots + 4 persistent Plan Registers $P_t$ passed across 2-step sub-trajectories.
  3. Global Action-Conditioned World Model lookahead + Goal-Energy scorer over top-4 candidate actions.
  4. PonderNet halting head + training-only subgoal text decoder probe.
  *(Omit foveal zoom, spatial $\hat{\sigma}^2$, and bug injection in Stage 0 to isolate the core latent-reasoning gain.)*
- **Data:** Existing 3.4k MiniWoB v2 train steps (74 train tasks) + 2,000 `Qwen3.8-27B` subgoal-labeled steps on the hardest multi-step train tasks (cost: **~$1.00** OpenRouter). Zero held-out task leakage.
- **Training:** 1,500 steps, batch 16, $K_{\text{train}}=4$, on Modal H100 (~1.0 h = **$4.70**).
- **Evaluation (local RTX 5060, $0):**
  - Primary: **20 held-out MiniWoB tasks × 5 seeds (100 episodes)** — exact same benchmark where `SFT-d` = 46%, `SFT-d` text-CoT = 43–45%, `d1.3-ultra` = 67%, `Lazy 27B planner + esc` = 72%.
  - Diagnostic ablation: Run the exact same Stage 0 checkpoint with forced loop depths $K \in \{0, 1, 2, 4, 8\}$ and adaptive PonderNet halting, plus **300 Mind2Web ranked `test_task` steps** (checking zero regression / lookalike gain).
- **Total cost:** **$5.70** ($4.70 Modal H100 + $1.00 OpenRouter) — comfortably under $10.

### 3.2 Go / No-Go Thresholds

| Metric (100 held-out MiniWoB ep, local only) | Current Baseline (`SFT-d`) | **GO Threshold** | **NO-GO / Pivot Signal** |
|---|---:|---:|---|
| **Held-out task success (adaptive halt)** | 46% (decide) / 45% (CoT) | **≥ 58%** (+12 pp, >2.5 SE) | **< 52%** → latent loop not bridging unseen tasks |
| **Test-time scaling gain ($K=4$ vs. $K=0$)** | 0 pp (fixed depth) | **≥ +6 pp** strictly monotonic | **≤ +2 pp** → loop collapsed to identity / $k=0$ shortcut |
| **OOD error-detection AUROC of $d_{\text{epist}}^{(0)}$ vs. raw conf** | ~0.72 OOD (est.) | **≥ +0.05 AUROC** over raw softmax | No AUROC gain → WM lookahead not discriminative enough |
| **RTX 5060 median / mean step latency** | 0.12 s / 0.12 s | **≤ 0.14 s median / ≤ 0.18 s mean** | > 0.25 s → KV-cache slicing overhead bug |
| **Mind2Web `test_task` ranked SR (300 steps)** | 59.0% | **≥ 59.0%** (no forgetting) | Drops > 2 pp → freeze prefix / add Mind2Web replay |

**Fast diagnostic if NO-GO:**
- If $K=4$ beats $K=0$ on *training* tasks by +10 pp but not on *held-out* tasks → bottleneck is teacher subgoal diversity (not architecture); expand `Qwen3.8-27B` subgoal traces across more varied tasks + Mind2Web before Stage 1.
- If $K=4 \approx K=0$ even on training tasks → the recurrent tail is bypassing Loop-LoRA; increase deep-supervision weight on $k \ge 2$ and randomly drop $k=0$ loss with $p=0.5$ during the first 500 warmup steps.

---

## 4. Prior Work, Why PRW Beats "Small VLM + Text CoT", and Risks

### 4.1 Closest Prior Work & How PRW Differs

1. **Recurrent-Depth & Latent-Reasoning Transformers:**
   - **Huginn** (Geiping et al., 2025, *"Scaling up Test-Time Compute with Latent Reasoning"*): Pretrains a 3.5B recurrent-depth LM from scratch with input-anchor injection for arbitrary test-time looping. *PRW adapts Huginn's anchor injection to a **pretrained** VLM's top 6 layers via zero-init Loop-LoRA over 12 workspace tokens — avoiding an 800B-token pretrain and keeping per-loop cost at ~5 ms.*
   - **Coconut** (Hao et al., 2024) & **Ouro** (2025): Continuous hidden-state "thoughts" fed back autoregressively. *Coconut replaces text tokens sequentially (still growing KV length); PRW updates a fixed 12-slot bidirectional workspace in-place with explicit candidate world-model rollouts.*
   - **HRM** (Wang et al., 2025) & **TRM** (Jolicoeur-Martineau, 2025, *"Less is More: Recursive Reasoning with Tiny Networks"*): Showed recursive latent refinement with deep supervision solves multi-step spatial/logical puzzles with tiny parameter counts. *PRW brings TRM-style recursive refinement + deep supervision to grounded multimodal GUI control.*
2. **Adaptive Computation & Halting:**
   - **ACT** (Graves, 2016) & **PonderNet** (Banino et al., 2021): Differentiable geometric halting. *PRW augments PonderNet's halting signal with **policy–world-model epistemic disagreement** $d_{\text{epist}}^{(k)}$ and **predictive-coding surprise** $\xi_t$, specifically addressing OOD overconfidence.*
3. **Latent World Models & GUI Agents:**
   - **V-JEPA 2 / V-JEPA 2-AC** (Meta FAIR, 2025): Action-conditioned latent world model over frozen visual representations enabling zero-shot planning without pixel generation. *PRW extends JEPA-style latent prediction to GUIs with **heteroscedastic spatial variance** $\hat{\sigma}^2$ so surprise separates UI bugs from benign dynamic content.*
   - **WebDreamer** (Gu et al., 2024) & **MobileDreamer** (2026): Use LLM text/sketch world models for lookahead planning, costing seconds per step. *PRW performs parallel lookahead over 4 candidates in latent space in <1 ms.*
   - **UI-TARS-2B** (ByteDance, 2025) & **UI-Venus-1.5 / 2** (Ant Group, 2026): Strong native GUI VLMs using System-2 text reasoning and RL verification. *PRW targets comparable accuracy at 10–50× lower average latency by moving planning and verification out of text tokens into latent recurrence.*
   - **Active Inference / Predictive Coding** (Friston) & **InnerJev / RLCD**: Unifying action selection and state verification under one surprise/free-energy objective while preserving calibrated single-pass readouts.

### 4.2 Why PRW Can Beat "Small VLM + Text CoT"

The repo's negative results (`docs/results.md` lines 39–40, 312–325) show *mechanistically* why text CoT failed at 2B:
1. **Information bottleneck & hallucination:** A 2B model cannot faithfully serialize 30 candidate boxes, visual layout, and state checkboxes into 140 text tokens without losing precision (it hallucinated `"already checked"` and mixed `[0]` vs. `[1]`). PRW's workspace operates directly on 2048-dim continuous vectors with **direct cross-attention back to the actual visual tokens and candidate embeddings on every iteration** — it cannot misquote an element index or forget what is on screen.
2. **Parallel candidate comparison vs. serial commitment:** Text CoT commits token-by-token down one greedy linguistic path. PRW evaluates **all top-4 competing actions' imagined next states in parallel** inside the bidirectional workspace before updating belief $q^{(k)}$.
3. **Compute-per-millisecond advantage:** On RTX 5060, 140 CoT tokens cost **~3.8 s** and add zero visual resolution. PRW spends **~0.04 s** for 4 latent loops **plus** high-res Active Foveal Zoom on lookalike elements — ~100× more visual-semantic deliberation per second.
4. **Native persistence & bug sensitivity:** Text CoT resets its scratchpad every step and has no calibrated visual prediction error. PRW carries latent subgoal state $P_t$ and precision-weighted visual expectations $(\hat{\mu}, \hat{\sigma}^2)$ across steps as a single closed loop.

### 4.3 Key Risks & Concrete Mitigations

| # | Risk | Severity | Concrete Mitigation |
|---|---|---:|---|
| 1 | **Loop collapse / trivial $k=0$ shortcut:** Model puts all capacity into $k=0$ and ignores $k \ge 1$ (same failure mode as RL shutting off text CoT). | High | Zero-init Loop-LoRA + deep supervision across all $k=0..K$ + Stage 0 mandatory monotonicity gate ($K=4$ must beat $K=0$ by ≥+6 pp) + random $k=0$ loss dropout ($p=0.5$) during warmup. |
| 2 | **World-model prediction blur / identity shortcut:** Consecutive GUI screens are 95% identical, so spatial WM predicts $\hat{\mu} \approx 0$ everywhere. | High | Predict **standardized, EMA-scaled deltas** (already proven in `WorldModelHead`: MSE 0.66 vs. 1.14 copy baseline!) + spatial focal weighting on changed tokens + counterfactual clean-vs-buggy hinge loss. |
| 3 | **Sim-to-real gap on UI bug verdicts:** Faults injected into MiniWoB/TodoMVC may not cover subtle real-world semantic bugs (e.g., wrong shopping cart total). | Med–High | Decompose bugs into (a) *physics/interaction bugs* (dead controls, wrong target, crashes, layout breaks — directly transfer via precision-weighted WM surprise) and (b) *semantic/logic bugs* (caught by Plan Register `expect` mismatch inside the same loop). Add Playwright fault injection on 3–5 diverse open-source web apps in Stage 1–2. |
| 4 | **Persistent state $P_t$ drift over long episodes (20+ steps):** Unseen trajectory lengths could cause $P_t$ norm explosion or forgetting. | Medium | Apply `RMSNorm` + gated residual update $P_t = \text{RMSNorm}((1-\gamma) P_{t-1} + \gamma \Delta P_t)$ (GRU-style gating prevents drift), plus random episode-prefix resets during training so $P_t$ recovers cleanly from any state. |
| 5 | **2B backbone knowledge ceiling on hard real-world web/desktop tasks:** Even with perfect latent planning, 2B may lack domain knowledge vs. Haiku 5.5 on obscure enterprise UIs. | Medium | PRW is completely backbone-agnostic: if 2B plateaus below Haiku after Stage 3, the exact same 28M-param PRW modules port directly onto `Qwen3-VL-4B` (fits in 8 GB RTX 5060 in INT4/FP8). |
| 6 | **Active Foveal Zoom overhead on multi-crop screens:** Cropping too many regions breaks latency targets. | Low–Med | Hard cap of $m \le 2$ crops × 16 tokens = 32 tokens max, fired at most once per step ($k=1$) only when top-2 margin $< \tau_m$ or $\max \xi_j > \tau_{\text{surp}}$. |

---

## 5. Expected Latency Profile

All numbers are **model + ranker wall-clock per step** in **bf16 (SDPA, batch=1)**, calibrated directly to the repo's measured RTX 5060 and H100 timings (`docs/results.md`: MiniWoB prefill ~0.10 s, Mind2Web 2050-tok prefill ~0.35–0.45 s, MiniLM window ranker ~0.03 s, 28L decode ~27 ms/tok on RTX 5060).

### 5.1 Compact Screens / MiniWoB (~450 tok, S1 1/3 → ~43 visual tok, `DeltaEncoder` active)

| Step Difficulty (Expected Share) | Compute Path Executed | RTX 5060 (8 GB, bf16) | H100 (80 GB, bf16) |
|---|---|---:|---:|
| **Easy (~60%)** | Delta ViT + surprise + single 28L prefill + $k=0$ halt | **0.09 – 0.11 s** | **0.015 – 0.022 s** |
| **Medium (~28%)** | Prefill + $k=2\text{–}3$ Recurrent Tail loops (12 tok × 6L + WM lookahead) | **0.11 – 0.14 s** | **0.018 – 0.027 s** |
| **Hard / Ambiguous (~12%)** | Prefill + Active Foveal Zoom (≤32 tok) + $k=6\text{–}8$ loops | **0.17 – 0.23 s** | **0.028 – 0.042 s** |
| **Bug Report (<2% of steps)** | Hard verification + ~100-tok JSON report decode (same backbone) | **~2.7 – 2.9 s** | **~0.30 – 0.40 s** |
| **Weighted Average (normal steps)** | | **~0.115 s** (median **~0.10 s**) | **~0.020 s** |

### 5.2 Real Web / Desktop 1280×960 (`DeltaEncoder` + S1 1/3 → ~350 visual tok, ~1,250 total tok + MiniLM ranker)

| Step Difficulty (Expected Share) | Breakdown (RTX 5060) | RTX 5060 (8 GB, bf16) | H100 (80 GB, bf16) |
|---|---|---:|---:|
| **Easy (~55%)** | Ranker (28 ms) + Delta ViT (15 ms) + 28L Prefill (150 ms) + $k=0$ halt (2 ms) | **0.19 – 0.23 s** | **0.028 – 0.038 s** |
| **Medium (~30%)** | Easy + $k=3$ Recurrent Tail loops (18 ms) + WM lookahead (3 ms) | **0.21 – 0.27 s** | **0.033 – 0.046 s** |
| **Hard / Lookalike / Surprise (~15%)** | Easy + Active Foveal Zoom on 2 crops (30 ms) + $k=6\text{–}8$ loops (45 ms) | **0.28 – 0.37 s** | **0.046 – 0.065 s** |
| **Bug Report (<2% of steps)** | Hard step + ~100-tok JSON bug report decode | **~3.0 s** | **~0.35 s** |
| **Weighted Average (normal steps)** | | **~0.23 s** (median **~0.21 s**) | **~0.035 s** |

> **Local RTX 5060 Acceleration Note:** The estimates above assume uncompiled eager **bf16** (matching `docs/results.md`). Because the RTX 5060 is Blackwell (`sm_120`) with native FP8/FP4 tensor cores, deploying the merged backbone in **FP8 / W4A16 + `torch.compile`** roughly halves weight-read latency (from 4.3 GB → ~1.5–2.2 GB), bringing real-web 1280×960 easy steps down to **~0.10–0.13 s** and MiniWoB easy steps to **~0.05–0.07 s** locally — **100–200× faster than Claude Haiku 5.5** with zero external API calls.
