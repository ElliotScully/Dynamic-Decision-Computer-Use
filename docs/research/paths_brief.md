# Brief: which paths are worth taking to reach the target (2026-12-03)

You are an independent advisor. Be objective and blunt: say what you think will and won't work, with
numbers where you can, and argue against our current plan if you think it's wrong. Read the repo
freely (`/mnt/Primary/Projects/Dynamic-Decision-Computer-Use`): `SPEC.md`, `docs/results.md`,
`docs/research/synthesis.md` (+ `opus.md`, `neon.md`, `sol.md`), `src/ddcu/`. Do not modify any
files except writing your memo. Do not run GPU jobs, Modal jobs or training.

## Goal
A computer-use agent that operates real apps (web first, desktop later) to **test them and find UI
bugs**. Target: Claude Haiku 5.5-level task success at much lower latency, using **only our own
trained models at runtime** (no escalation to an API model). Training-data teacher: Qwen3.8-27B
(Apache-2.0) via OpenRouter; Claude/GPT/Gemini outputs must not be used as training data.

## Where we are
- Model: Qwen3-VL-2B (also trying UI-Venus-1.5-2B) + LoRA, with a **decide readout**: one forward
  pass scores every on-screen candidate element/action (no text generation), ~0.07 s/step on an A10,
  ~0.1 s on the local RTX 5060. S1 screen tokenizer prunes ~2/3 of visual tokens.
- Training: SFT on ~teacher traces (MiniWoB train tasks), self traces, Qwen3.8-27B hindsight
  subgoals, our-own-planner text, honest Mind2Web with hard negatives, grounding replay.
- Results (our own model only):
  - Held-out MiniWoB (20 unseen task families, 10 seeds): **46–47.5%** (Haiku 5.5 ≈ 84%, at 13–18 s/step).
    Per task: easy click/form tasks 80–100%; book-flight, click-shades, click-checkboxes-soft,
    daily-calendar, copy-paste-2 at 0/10; drag 20%; multistep 38%.
  - ScreenSpot-v2 (300, text): 86% (UI-Venus-1.5-2B base: 92%).
  - Mind2Web honest, top-30 ranked candidates, step SR task/website/domain: 53–56 / 43–45 / 43.
  - The latest recipe changes (subgoals, own planner, hard negatives) did **not** move benchmarks
    vs the previous checkpoint (within noise). Train-set val accuracy ~93–95%.
- Planned/ongoing:
  - **ECHO** (docs/research/opus.md): looped latent "think" block over layers 16–21 with
    point-evidence, stability halting, then predict-effect → surprise → bug verdict. Pilot
    (~$7.50, K=1 control vs K~U{1..6}) about to run. Untrained double-loop pre-check: −0.6/+1.4 pp.
  - **App factory** (starting now): ~250 LLM-written synthetic web apps (MiniWoB core.js format,
    some at 375x667 phone size), each with a JS **oracle** that gives the exact next action → free
    exact gold traces; train/held-out split by app; then SFT and measure transfer to held-out MiniWoB.
  - **Bug-injection env** done: 8.5k labeled transitions (ok / agent mistake / bug type) from
    programmatic fault injection in MiniWoB; trivial pixel baselines reach 0.60 P / 0.29 R.
- Constraints: compute budget ~$100 Modal total (~$35 billed so far, ~$65 left) + possibly student
  credits; ≤8 concurrent Modal GPUs; local 8 GB RTX 5060 is shared with the display (not usable for
  2B training/eval); a solo developer + AI coding agents (subagents can write lots of code/apps).

## Questions to answer (memo, ≤ ~1,500 words)
1. Is Haiku-5.5-level success on held-out tasks realistic for a 2–4B model trained this way? What's
   your honest ceiling estimate for our budget, and for ~$500 and ~$2,000?
2. Rank the candidate paths by expected gain per dollar, with rough expected pp on held-out
   MiniWoB and on a real-app setting: app factory (scale, design), RL on synthetic apps with
   oracle/programmatic rewards, bigger backbone (4B/7B), better teacher data, ECHO loop, test-time
   search/verification (e.g. act → check → retry using the surprise signal), distillation from a
   larger open model, other ideas you think we're missing.
3. Is MiniWoB held-out even the right yardstick for "test real apps and find UI bugs"? What
   evaluation would you build instead (cheaply), and what should the bug-finding product loop be?
4. What would you stop doing or cut?
5. A concrete 2-week plan with budget lines.

Write your memo to `docs/research/paths_<your-name>.md` (name given in your task) and reply with
a 10-line summary.
