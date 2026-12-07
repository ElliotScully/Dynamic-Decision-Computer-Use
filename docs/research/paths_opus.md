# Paths to the target: an independent memo ("opus", 2026-12-03)

Brief: [paths_brief.md](paths_brief.md). Read: `SPEC.md`, `docs/results.md`, `src/ddcu/`. This memo does not follow
the earlier memos and disagrees with parts of the current plan.

## 0. The diagnosis everything else follows from

Held-out MiniWoB has been flat at 46–49% across SFT-c, rl-a, rl-b, SFT-d, rl-c and SFT-e. Over the
same runs, train-task success rose from 79% to 81% and val accuracy reached 93–95%. The model learns
the 74 training task families and nothing past them. The held-out failures are **missing skills**,
not a lack of thinking depth:
- keyboard is 0% (copy-paste-2 needs Ctrl+C/V);
- click-shades needs colour discrimination;
- click-checkboxes-soft needs synonym matching;
- book-flight and daily-calendar need date pickers and autocomplete;
- drag is 20%.

Our own data backs this up:
- local reasoning never beat decide at 2B (S4, rl-b, rl-c);
- the untrained double loop gave −0.6/+1.4 pp;
- an external planner that *names the steps* lifted the same actor to 67–72%, about Haiku's level
  on the 38-episode subset, and its remaining failures were the actor ignoring `Current step`.

The bottleneck is **coverage of task families plus following instructions step by step**. Latent
depth is not the bottleneck. A loop cannot add a skill that the data never showed.

Measurement caveat: 20 held-out tasks means about 20 independent units. One task going from 0/5 to
5/5 moves the score by 5 pp. Report task-clustered bootstrap intervals; the true uncertainty is
nearer ±7 pp than the ±4.5 pp from episode counts.

## 1. Is Haiku-level realistic for a 2–4B model?

**On open-ended held-out MiniWoB (≈84%): not within these budgets.** Haiku brings broad world
knowledge and reading, which a 2–4B model trained on a few hundred environments won't match on
arbitrary unseen tasks. The best 2026 small models fit this picture:
- Ferret-UI Lite 3B: strong grounding (SS-v2 91.6%), but only 28% on AndroidWorld and 19.8% on
  OSWorld [1];
- WildAWM: 4B models trained in synthetic worlds gain out of distribution, but only with a strong
  warm start [2].

**For the product task, executing a written test case on a web app, Haiku parity is realistic.**
The test case is the plan. Our two-clock result shows this actor plus a plan already reaches about
Haiku. The work left is making the actor follow steps reliably, and that is learnable from oracle
data.

Honest ceilings (held-out MiniWoB, own models only; "step-given" means success on held-out apps
when the test steps are provided):

| Budget | Held-out MiniWoB | Step-given, held-out apps | What buys it |
|---|---|---|---|
| ~$65 (now) | 55–62% | 70–80% | app factory + DAgger + step-following, 2B |
| ~$500 | 63–72% | 80–88% | above at 1–2k apps, 4B backbone (GUI-Owl-1.5-4B / Qwen3-VL-4B), RL |
| ~$2,000 | 70–78% | ~85–90% | plus 3–5k apps, 7B for teacher/self-play, multi-round RL |

The practical maximum is about 90%, because no system, Haiku included, solves book-flight or
daily-calendar.

## 2. Paths ranked by expected gain per dollar

| # | Path | Held-out MiniWoB | Real-app / step-given | Cost | Verdict |
|---|---|---|---|---|---|
| 1 | **App factory with state-based oracles + DAgger** | +8 to +15 pp | +15 to +25 pp | $15–25 | Do now; redesign as below |
| 2 | **Step-following training** (oracle-generated `Current step` text) | +0 to +3 (no steps) | +10 to +20 | ~$0 extra (same runs) | Do now; core of the product |
| 3 | **Act → observe → verdict → retry once** (heuristic, uses surprise/DOM diff) | +2 to +5 | +3 to +8 | ~$0 | Do now; label retries for bug reports |
| 4 | RL (GRPO) on factory apps with oracle rewards | +2 to +6 | +2 to +5 | $10–20 | After DAgger plateaus |
| 5 | 4B backbone | +3 to +8 | +3 to +8 | ~2× every run | At the $500 tier, once the data recipe is proven |
| 6 | Better teacher data (Qwen3.8-27B) | +0 to +2 | +2 to +4 (sites with no oracle) | $5 | Only for real sites without oracles |
| 7 | Larger open-model distillation | +1 to +3 | +2 to +4 | $20+ | Low: OpenRouter gives no logits, and the teacher is weak here |
| 8 | **ECHO loop** | +0 to +3 | ~0 | $7.5 pilot, $30+ stage B | Defer (see §4) |

Notes:
- **Path 1 needs a design change.** An oracle that replays a scripted gold sequence gives pure
  behaviour cloning with no recovery data. Write each oracle as `next_action(app_state)`, a function
  of the *current* state. Then roll out the student, label every state it visits with the oracle,
  and retrain: DAgger with free, exact, on-policy labels.
  - That is strictly better than GRPO wherever an oracle exists: dense exact supervision against a
    sparse reward.
  - It also beats our teacher, which solves only 73.6% of train tasks; the student already passed it.
  - Literature support:
    - GUI-GENESIS: code-native assertion rewards, +14.5 pp over base on held-out real tasks [3];
    - AutoWebWorld: FSM sites, $0.04 per verified trajectory, steady WebVoyager and Online-Mind2Web
      gains as data grows [4];
    - WebAgent-R1: Qwen2.5-3B goes from 6.1% to 33.9% on WebArena-Lite with RL after a
      behaviour-cloning warm-up [5].
- **Factory spec I'd insist on:**
  - **Skill matrix first:** date pickers, autocomplete, keyboard shortcuts and clipboard, drag
    lists, colour/shape choice, soft-matching labels, modals, tables, scrolling containers,
    multi-page wizards. Sample apps to cover the matrix.
  - **Size:** real viewports (1280×800 and 375×667), not only 160×210 MiniWoB canvases.
  - **Oracle text:** each oracle emits `(action, step text, expected effect)`. The expected effect
    trains the verdict head directly.
  - **Validation gates:** the oracle solves 20/20 seeds, a random policy scores < 20%, and seeds
    yield distinct layouts.
  - **Split by app *and* skill family.** Keep 20% of apps held out as a second yardstick with more
    than 20 units.
  - **Decontamination:** LLMs know MiniWoB. Never show the generator the held-out task list. Use an
    embedding/DOM similarity check against the 20 held-out tasks, and report results with and
    without near-duplicates, or the held-out gain is not believable.
  - **Licence check:** if Claude subagents write the app code, their output becomes training
    *inputs* (rendered screenshots). That is arguably covered by the "no Claude outputs as training
    data" rule. Have Qwen3.8-27B or an Apache-2.0 open coder write the apps, or get a ruling first.
- **Path 3 conflicts with bug-finding, so it needs care.** GUITester names "goal-oriented masking"
  (agents working around defects instead of reporting them) and "execution-bias attribution"
  (defects blamed on the agent) as the main failure modes of agent testers [6]. Retrying is fine,
  but the first anomaly must be logged, and a retry that succeeds by another route is itself a
  finding.

## 3. Is held-out MiniWoB the right yardstick?

No. It measures zero-shot inference of what a toy 160×210 task wants. The product needs four other
things:
1. finishing a *written* test case on a realistic app;
2. telling app bugs from its own mistakes;
3. few false alarms;
4. speed.

Keep MiniWoB held-out (10 seeds, clustered CI) as a regression check only.

**Cheap evaluation to build ("TestBench-lite", CPU only, about 3 agent-days):**
- **Apps:** 5–8 self-hosted open-source web apps in Docker (TodoMVC variants, a RealWorld/Conduit
  front end, a small shop, a calendar, a form-heavy admin UI), plus the held-out factory apps.
- **Test cases:** 10 natural-language test cases per app. Write them by hand or offline; offline
  authoring of *evaluation* material with Qwen3.8-27B is fine.
- **Bugs:** 60–100 bugs from **source mutation** (negated condition, dropped handler, off-by-one
  index, wrong route, swapped field binding, CSS overlap). Labels are exact, as in the WebTestPilot
  setup (4 apps, 100 injected bugs) [7].
- **Metrics:**
  - step and test completion on clean builds;
  - bug P/R per run;
  - false alarms per clean test run;
  - masking rate (a bugged run ends "pass");
  - median and p90 step latency.

**Product loop:**
1. Input: URL + NL test cases.
2. For each step:
   - decide the action (0.1 s);
   - commit the expected effect;
   - act;
   - observe the screenshot **plus free deterministic signals**: a11y/DOM diff, console errors,
     network 4xx/5xx, axe-core, element overlap from boxes.
3. Verdict: ok / own mistake / suspected bug.
   - On a suspected bug: retry once by another route (keyboard instead of click, a re-located
     element). Then **replay the prefix from a clean state 2–3×** to confirm it reproduces.
4. Report: repro steps, before/after frames, the signals that fired, and a short video.

Deterministic signals catch most crashes, dead endpoints and a11y bugs at zero model cost, so the
model only has to judge "did the expected effect happen". Exploration mode (a state-graph crawl with
the model ranking candidates) comes after this works.

## 4. What I'd stop or cut

- **ECHO stage B, and the pilot unless it has already launched.**
  - The evidence that looping adds skill is weak:
    - our untrained loop was within noise;
    - every local-reasoning variant lost to decide;
    - retrofitted recurrent VLMs show *no* test-time scaling (TinyLLaVA, r = 2–16) [8].
  - The pilot's data is the same 74-task mix, so a null result would tell us little.
  - If it is already running, finish it and stop there. Re-test looping only on a factory-trained
    base.
  - Keep the useful part: train the **verdict head as a plain classifier** on the 8.5k transitions
    plus DOM diff. That needs no loop.
- **Recipe tweaks on the 74-task set** (subgoals, hard negatives, Mind2Web text options). Three
  rounds have moved nothing held out.
- **RL on MiniWoB train tasks.** It is saturated; rl-a/b/c added 0 held out.
- **The gate/router and the local reason path from the SPEC.** They are dead at 2B. Keep the
  calibration only.
- **Cloud-escalation experiments** (d1, the 27B planner). They break the runtime rule; keep them
  only as labelled upper bounds.
- **Porting to Qwen3.5-family models.** Not now.
- **A standalone UI-Venus SFT trial.** Fold it into the factory SFT instead: one run per base on
  the same data.

## 5. Two-week plan (~$65 Modal + OpenRouter)

**Week 1**

| Days | Work | Compute | $ |
|---|---|---|---|
| 1–3 | Factory v1: 150 apps covering the skill matrix, state-based oracles with step text and expected effect, validation gates, decontamination check, 30 apps held out | CPU + OpenRouter app-writing | OR ~$5 |
| 1–3 | TestBench-lite: 5 OSS apps, 50 test cases, about 60 mutation bugs | CPU | 0 |
| 3 | Verdict head (classifier) on transitions + DOM/console signals; evaluate on bug-env held-out and TestBench | A10 | 2 |
| 4–5 | SFT-f = SFT-e mix + oracle traces with `Current step` (50% of samples), on **both** Qwen3-VL-2B (SFT-e) and UI-Venus-1.5-2B; keep the winner | H100 2×1 h | 12 |
| 5 | Evaluation: held-out MiniWoB ×10, held-out apps (with and without steps), TestBench, SS-v2 subset | A10 | 4 |

**Week 2**

| Days | Work | Compute | $ |
|---|---|---|---|
| 6–8 | DAgger ×2: student rollouts on train apps (Chrome CPU workers, model on A10), oracle relabel, retrain | A10 + H100 | 18 |
| 7 | Data-scaling check: SFT on 50/100/150 apps (short runs). The slope decides whether to go to 400 apps or to a 4B model | H100 short ×2 | 6 |
| 9–10 | Factory v2 (+150 apps) if the slope is positive; GRPO with oracle rewards on apps where DAgger plateaus | A10 | 12 |
| 10 | Final evaluation + retry/verdict loop on TestBench; write up | A10 | 3 |
| – | Reserve (reruns, chromedriver crashes) | – | 8 |

Total: about $65 Modal + $5 OpenRouter. ECHO's $7.5 comes out of the reserve only if it is already
running.

**Go/no-go at day 5:**
- held-out factory apps improve by ≥ 10 pp over SFT-e;
- held-out MiniWoB improves by ≥ 5 pp with a clustered CI that excludes 0.

If neither holds, the factory apps are too MiniWoB-shaped or too easy. Fix the skill matrix before
scaling the factory.

## Sources

1. Ferret-UI Lite, arXiv 2509.26539 — https://arxiv.org/abs/2509.26539
2. Agent World Model in the Wild (WildAWM), arXiv 2610.26828 — https://arxiv.org/html/2610.26828v1
3. GUI-GENESIS, arXiv 2602.14093 — https://arxiv.org/abs/2602.14093
4. AutoWebWorld, arXiv 2602.14296 — https://arxiv.org/abs/2602.14296
5. WebAgent-R1, arXiv 2505.16421 — https://arxiv.org/abs/2505.16421
6. GUITester, arXiv 2601.04500 — https://arxiv.org/abs/2601.04500
7. WebTestPilot, arXiv 2602.11724 — https://arxiv.org/abs/2602.11724
8. Retrofitting Recurrent VLMs from Pretrained Backbones, arXiv 2610.22075 — https://arxiv.org/html/2610.22075
   (positive counterpoint for text LMs: McLeish et al., arXiv 2511.07384)
- Also consulted: ScaleWoB (2605.25160), InfiniteWeb (2601.04126), UI-Genie (2505.21496), ZeroGUI (2505.23762).
