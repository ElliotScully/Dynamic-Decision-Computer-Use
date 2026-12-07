# Independent Path Assessment: Fast, Reliable UI-Testing Agents (`neon`, 2026-12-03)

**TL;DR:** Stop treating Qwen3-VL-2B + ECHO as the main path. Two empirical facts in your repo overturn the current plan:
1. **`sft-e-venus` (`UI-Venus-1.5-2B`, Apache-2.0) already broke your 46–48% plateau**, hitting **55.5% held-out MiniWoB (+7.5 pp)**, **47.0% Mind2Web unseen domain (+5.0 pp)**, and **91.7% ScreenSpot-v2 (+4.0 pp)** for ~$5.50 (`runs/evals/sft-e-venus/`).
2. **Single-pass 2B decide hits a structural wall** near ~65–68% on unseen multi-step/algorithmic tasks (Liquid's System-1 `d1.3-ultra` caps at 67%).

Spend your remaining ~$65 on: **GUI-pretrained 2B→4B backbone (4-bit/FP8 on RTX 5060) + realistic multi-page App Factory (not 160×210 MiniWoB clones) + hybrid TYPE/SELECT value decoding + Act→Verify→Retry/Report trained on your bug-injection transitions**.

---

## 1. Is Haiku-5.5-level success realistic for a 2–4B model?

**No for a single-pass 2B decide model; yes (approaching Haiku-5.5 reliability on real web QA flows at 10–30× lower latency) for a 4B GUI-pretrained backbone with hybrid decide/short-generation + test-time verification—at $500–$2,000, not $65.**

Per-task held-out MiniWoB scores (`runs/v2/sft-e-step1500/decide_heldout.jsonl`, 95/200 = 47.5%) show why SFT-c/d/e stalled:
- **15% fails even for frontier models:** `book-flight`, `book-flight-nodelay`, and `daily-calendar` are 0/2 for Haiku 5.5 and unsolved by `d1.3-ultra` and `Qwen3.8-27B` planner (`docs/results.md`).
- **15% tests non-QA trivia:** `click-shades` (color perception), `click-checkboxes-soft` (synonyms), `tic-tac-toe` (2D game-tree search).
- **Single-pass System-1 caps early:** `d1.3-ultra` scores **67%** on your held-out suite, failing drag-sort and multi-step tracking (`drag-shapes` 1/5, `drag-sort-numbers` 1/5, `social-media-some` 0/5).

2026 open models show **4B is the real inflection point**: `Fara-1.5-4B` (Microsoft, MIT, Qwen3.5-4B; arXiv:2606.20785) reaches **80.8% WebVoyager / 57.3% Online-Mind2Web**, and `GUI-Owl-1.5-4B-Instruct` (Alibaba, MIT, Qwen3-VL-4B; arXiv:2602.16855) hits **48.2% OSWorld-Verified / 69.8% AndroidWorld / 93.2% ScreenSpot-v2**. Both used **billions of GUI mid-training tokens + synthetic/live flywheels + online RL**, not LoRA on 3.4k MiniWoB traces. Crucially, `docs/results.md` ruled out 4B only because bf16 is 8.9 GB > 8 GB; **4-bit/FP8 quantization on RTX 5060 (Blackwell native FP4/FP8) uses ~3–4 GB VRAM and runs faster than bf16**.

| Budget (own models) | Architecture & Data | Held-out MiniWoB | Real Web QA (6–10 steps) |
|---|---|---|---|
| **~$65 left ($100 total)** | `UI-Venus-1.5-2B` or 4-bit `GUI-Owl-1.5-4B` + 250 realistic apps + value-gen + Act→Verify→Retry + curriculum RL | **62–68%** (70–75% on 17 non-broken) | **58–64% step SR** (~30–40% FCR w/ retry) |
| **~$500** | 4B GUI backbone (`GUI-Owl-1.5-4B` or `Fara-1.5-4B`) + 1,000+ multi-page apps + 80k oracle traces + 400-update GRPO + verifier | **70–76%** | **66–72% step SR** (~45–55% FCR) |
| **~$2,000** | Full-FT 4B–8B GUI backbone (`GUI-Owl-1.5-8B` / `Fara-1.5-9B`), 2,500+ synthetic + OSS apps, GRPO/MRPO, decide + short CoT on hard steps | **76–82%** (near Haiku 84%) | **60–70% FCR** (Haiku-class QA, <0.3 s median) |

---

## 2. Candidate Paths Ranked by Gain per Dollar

Starting from `sft-e-venus` (**55.5% MiniWoB / 55-49-47% Mind2Web honest / 91.7% SS-v2**), ranked for real-app bug finding:

| Rank | Path | Cost | Δ MiniWoB | Δ Real-App | Evidence |
|---|---|---|---|---|---|
| **1** | **GUI-pretrained backbone: `UI-Venus-1.5-2B` → 4-bit `GUI-Owl-1.5-4B` / `Fara-1.5-4B`** | $5.50 (done) / $12–15 (4B) | **+7.5 pp (done)**; **+5–8 pp** (4B) | **+5 pp domain**; **+8–14 pp** (4B) | Best proven ROI (~1.4 pp/$). `UI-Venus-1.5` (arXiv:2602.09082) brings 10B GUI mid-training tokens; `GUI-Owl-1.5-4B` is drop-in Qwen3-VL-4B (MIT). |
| **2** | **Hybrid value decoding for TYPE/SELECT** *(missing from brief)* | $0 code (in SFT) | +0–2 pp | **+6–10 pp step SR** | Regex `text_options` leaves **28–40% of Mind2Web TYPE/SELECT steps unsolvable** (`docs/results.md`). Keep 0.07 s decide for `(element, action_type)`; decode 3–10 value tokens *only* on TYPE/SELECT (~15% of steps). |
| **3** | **App Factory v2 (InfiniteWeb-style multi-page apps + JS oracles)** | $0 gen + $8–10 SFT | **+5–9 pp** | **+10–15 pp FCR** | *InfiniteWeb* (arXiv:2601.04126, ACL) shows TDD-verified, visually diverse synthetic apps transfer zero-shot to OSWorld & Online-Mind2Web. JS oracles give **100% gold traces at $0/step**. |
| **4** | **Test-time Act → Verify → Retry/Report** (bug-transition verifier) | $5–8 SFT + $0 API | **+4–7 pp** | **+8–15 pp FCR** + bug detector | At 0.07 s/step, bounded retries on `agent_mistake` recover top-2/3 misses while turning your 8.5k transitions into the core bug classifier. |
| **5** | **Curriculum Online RL (GRPO) on 250+ synthetic apps** | $15–20 (A10) | **+3–6 pp** | **+5–8 pp FCR** | RL on 74 MiniWoB tasks gave **0 pp** held-out (`rl-a/b/c`) from train saturation. Per *WebRL* (ICLR 2025) & *UI-R1*, RL works *only* across hundreds of apps filtered to 15–85% pass rate with higher temp. |
| **6** | **Distillation from larger open model (`Qwen3.8-27B` / `GUI-Owl-1.5-32B`)** | $5–10 API + $6 SFT | +1–3 pp | +3–6 pp | Hard-label subgoal SFT plateaued (`sft-e` +0.5 pp). Use *only* on real OSS apps without JS oracles, or via soft-logit distillation. |
| **7** | **ECHO looped latent workspace** | $7.50 pilot + eng | **+0–3 pp** | **+0–2 pp** | **Worst ROI.** *Ouro* (arXiv:2510.25741) needed 7.7T looped pretraining tokens. Retrofitting 6 looped layers in 1,200 LoRA steps on saturated data (untrained Δ = −0.6/+1.4 pp) risks 0 pp while breaking vLLM/4-bit serving and Qwen3.5 upgrades. |

---

## 3. Right Yardstick & Bug-Finding Product Loop

**MiniWoB held-out is the wrong yardstick.** Past ~55%, chasing MiniWoB optimizes for 160×210 toy DOMs, 3 broken datepickers, color shades, and tic-tac-toe—not React/Next.js SPAs at 1280×800 or 375×667.

### Cheap Replacement Eval: `RealQA-Bench` ($0 GPU, 2–3 days via subagents)
Keep the 17 non-broken MiniWoB tasks strictly as a **regression canary**, and optimize for:
1. **30–35 realistic web apps:** 20–25 held-out App Factory templates + 8–10 lightweight local OSS apps (checkout, CRUD table, Kanban drag-board, calendar booking, auth/settings at 1280×800 and 375×667).
2. **120 multi-step user journeys (4–12 steps)** with programmatic assertions → **Primary Actor Metric: Flow Completion Rate (FCR)**.
3. **500+ seeded bugs across 9 families:** your 6 `ddcu.env.bugs` families *plus* **console/JS exception & 5xx**, **state loss on reload**, and **responsive overflow / clipped CTA**, paired with benign hard negatives (150–400 ms delay, form validation, intended no-ops) → **Primary Product Metrics: Episode Bug P/R and False-Alarm Rate (target FAR < 5%)**.
4. **Full-viewport Mind2Web eval:** drop the target-centered crop bias so honest step SR measures real pages.

### Bug-Finding Product Loop (Telemetry + Vision)
Pair free Playwright/CDP signals with your fast local model:
1. **Tier 0 — Deterministic CDP Watchers ($0, 0 ms):** Flag console errors, uncaught exceptions, HTTP 4xx/5xx, broken images, horizontal overflow (`scrollWidth > clientWidth`), and occluded interactive boxes automatically.
2. **Tier 1 — Fast Local Actor (~70–150 ms/step):** `decide` picks `(element, action_type)` on ranked candidates + compressed screen; short value-decode runs only on TYPE/SELECT. Executes journeys plus cheap fuzzing (empty submits, boundary inputs, mobile viewport, reload/back).
3. **Tier 2 — Post-Action Transition Verifier (~70 ms, same backbone, no loop):** Given `(before_screen, action, after_screen, dom_diff)`, trained on your 8.5k+ fault transitions, outputs `{OK, AGENT_MISTAKE, BUG:<family>}`:
   - **`AGENT_MISTAKE`** → **retry** 2nd-best logit or backtrack 1 step (max 2 retries), boosting FCR.
   - **`BUG:<family>`** → **confirm before filing** (wait 1.2 s against slow loads; re-click once; attach console/network/DOM diff) → emit reproducible Playwright script + annotated screenshots.

---

## 4. What to Cut Immediately

1. **Kill/freeze ECHO looped workspace.** Skip the $7.50 pilot if unlaunched; if running, demand ≥ +5 pp over control or cut it. Build post-action surprise/verdict as a plain, vLLM/4-bit-compatible classifier.
2. **Retire base Qwen3-VL-2B.** `UI-Venus-1.5-2B` already beat it everywhere (`runs/evals/sft-e-venus/`).
3. **Stop S2 mid-training and Box-head training.** Venus/GUI-Owl have 10B+ GUI mid-training tokens and beat S2-c's Box head by 15 pp on ScreenSpot-v2.
4. **Stop RL on MiniWoB's 74 train tasks.** Three runs (`rl-a/b/c`) gave 0 pp held-out transfer.
5. **Stop 2B local CoT / own-planner SFT.** Five runs proved 0 pp gain at 20–40× latency.
6. **Stop generating 160×210 MiniWoB clones in the App Factory.** Subagents cost the same to write real 1280×800 / 375×667 multi-page web apps; enforce CSS/layout diversity and CI oracle gates (`oracle = 100%`, `random < 10%`).
7. **Pause S1 tokenizer tuning** until backbone (2B vs 4B) and real-screen resolution are locked.

---

## 5. Concrete 2-Week Plan ($54 of $65 Modal Budget; $11 Reserve)

| Days | Workstream | Deliverables & Gate | Modal $ |
|---|---|---|---|
| **1–3** | **Foundation & App Factory v2** | Lock `sft-e-venus` baseline. Add hybrid TYPE/SELECT value decoding. Subagents build **200–300 realistic multi-page apps** (desktop + mobile, varied CSS/widgets, verified JS oracles, evaluators, 9-family fault hooks; 85/15 split) + `RealQA-Bench`. | **$0** |
| **4–6** | **4B Backbone Bake-off** | Benchmark 4-bit/FP8 `GUI-Owl-1.5-4B-Instruct` on RTX 5060 (gate: <5 GB VRAM, <0.25 s/step). Matched SFT on current mix + first 100 apps: `GUI-Owl-1.5-4B` (~$11 H100) vs `UI-Venus-1.5-2B` (~$6 H100) + evals ($1). **Gate:** pick winner on `RealQA-Bench` FCR + Mind2Web honest. | **$18** |
| **7–10** | **Scale Data + Actor/Verifier** | Harvest 40k–60k oracle traces + 15k–20k fault transitions from 250+ apps (CPU, $0). Train **SFT-g** on winner (actor + TYPE value-gen + `(before, action, after)` bug verifier, ~$12 H100). Wire Tier-0 CDP + Tier-2 Verifier + retry/confirm loop. Eval all suites (~$4 A10). | **$16** |
| **11–14** | **Curriculum RL + Final Eval** | Run **GRPO (`rl-d`)** across 250+ apps (~120 updates on A10, ~$16): filter to 15–85% SFT pass rate, T=1.2 exploration, oracle-progress + completion reward, no local CoT. Final ablations (SFT vs RL, ±retry/verify, bug P/R/FAR, ~$4 A10). | **$20** |
| — | **Total / Reserve** | **$54 planned + $11 buffer** for one rerun/hotfix. | **$54 / $65** |
