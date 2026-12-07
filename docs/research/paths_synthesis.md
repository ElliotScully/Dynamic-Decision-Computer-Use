# Paths review: what Opus and Neon agree on (2026-12-03)

Memos: [paths_opus.md](paths_opus.md), [paths_neon.md](paths_neon.md). Brief: [paths_brief.md](paths_brief.md).

## Agreed
- **Haiku's ~84% on open-ended held-out MiniWoB is out of reach on our budget.** Ceiling estimates:

  | Budget | Opus | Neon |
  |---|---|---|
  | ~$65 | 55–62% | 62–68% |
  | ~$500 | 63–72% | 70–76% |
  | ~$2,000 | 70–78% | 76–82% |

  Both think Haiku-level results on the *product* task (running written test flows on web apps) are realistic.
- **Defer the ECHO loop.** Our pre-check was flat, retrofitted loops showed no test-time gain in published work, and Ouro needed looped pretraining. Keep the post-action verdict as a plain transition classifier, trained on `data/transitions/`.
- **The app factory is the main lever:**
  - realistic multi-page apps at real viewport sizes, not 160×210 clones;
  - oracles that work from the current state, enabling DAgger and later RL with exact rewards;
  - held-out MiniWoB names kept away from authors.
- **Demote MiniWoB held-out to a regression check,** with uncertainty computed per task (±7 pp at 20 tasks).
- **Build a product benchmark:**
  - realistic apps;
  - written test flows, scored by flow completion rate;
  - injected bugs, scored by bug precision and recall and false-alarm rate (target under 5%).
- **The product loop is act → verify → retry or report.**
  - Free browser telemetry (console errors, 4xx/5xx responses, overflow, occlusion) sits alongside the vision verdict.
  - A suspected bug must reproduce before it's filed.
- **Cut:**
  - recipe tweaks on the 74 MiniWoB tasks;
  - RL on MiniWoB (rl-a/b/c gave 0 pp held out);
  - local CoT and the gate path;
  - S2/box head.

## Where they differ
| | Opus | Neon |
|---|---|---|
| Backbone | 4B only at the $500 tier; run UI-Venus on factory data first | 4B GUI-pretrained (GUI-Owl-1.5-4B / Fara-1.5-4B) bake-off now (~$18) |
| Extra lever | step-following training, DAgger rounds | hybrid TYPE/SELECT value decoding for Mind2Web's unsolvable steps |

## Decision
1. **UI-Venus-1.5-2B is the base** (55.5% held-out, +7.5 pp, on the same data).
2. **ECHO pilot is deferred.** The $7.50 goes to the factory.
3. **App factory v2,** run by Sonnet agents: the harness first, then about 8 app writers. Then oracle traces → SFT-f (UI-Venus, `--patience 2`), then DAgger rounds.
4. **Product benchmark:** built in parallel by a Sonnet agent, CPU only.
5. **Decide later:**
   - a 4B backbone bake-off, once factory data exists, so both backbones train on the same data;
   - value decoding, if Mind2Web becomes a priority.
