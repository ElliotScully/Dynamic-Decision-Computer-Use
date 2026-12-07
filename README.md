# Dynamic Decision Computer Use

**An open vision-language model that tests web apps by using them, built as a hybrid of fast
decisions and slower reasoning. It clicks through user flows the way a QA tester would, takes
routine steps in a single forward pass (0.1 to 0.2 seconds on a consumer GPU), and is designed to
stop and reason only on the steps where it is unsure.**

## The problem

Teams currently test their user interfaces in one of two ways, and both have real limits.

- **Scripted end-to-end tests** (Playwright, Cypress) have to be written by hand for every flow,
  and they break whenever the page layout changes.
- **Large computer-use agents** (Claude, GPT or Gemini driving a browser) can follow a flow from
  a plain description, but they take seconds per step and cost money on every run. In my tests,
  Claude Haiku 5.5 took about 15 seconds per step. A single release can need thousands of flow
  runs.

A small model that can follow a flow from a description, while being fast and free enough to run
on every commit, would close that gap. That is what I am building, and I measure it on real apps
with real injected bugs.

## What is different about this project

1. **A hybrid decision and reasoning architecture.** At each step the model reads a screenshot,
   the page's interactive elements and its recent actions, then picks one of the offered actions
   (click, type, key press, scroll or DONE). On the fast path, the answer is read from a single
   token with no generated text, so a step is about 100 times faster than an agent model, runs
   locally and has no per-call cost. The same readout gives a calibrated probability for each
   action, and when that confidence is low, the step goes to a slower reasoning path instead.
   Most steps in a test flow are routine, so the system pays for reasoning only where it is
   needed.
2. **Built for testing, not only for finishing tasks.** The model is trained to say DONE when a
   flow is complete, so a flow that does not complete is a meaningful signal. I built
   **TestBench** for this: 8 real open-source web apps (TodoMVC, a RealWorld blog, a kanban board,
   an admin dashboard and others) with checks for each flow and 102 injected bugs across 8
   families, including dead controls, clicks that land on the wrong element, stale displays,
   lost state and broken layouts.
3. **Verified training data without human labels.** The **app factory** is 252 generated web
   apps. Each one comes with an oracle that solves it and a check that confirms the result, so
   every training trace and reward is correct by construction. Training on these apps doubled
   success on apps the model had never seen.
4. **A small budget, open code and honest measurement.** Everything so far ran on one 8 GB RTX
   5060 and about $100 of cloud GPU time. Every result has a 95% interval from a paired bootstrap
   over whole flows or apps, and I report the ideas that failed next to the ones that worked.

## Results

### Training on generated apps doubled task success

![Training on generated apps doubled task success](docs/img/progress.png)

Before the factory data, the model kept acting after a task was finished and often undid its own
work. The factory traces taught it when to stop.

### Bug finding depends on how reliably the model completes flows

![What catches injected bugs on TestBench](docs/img/bugs.png)

Browser telemetry alone (console errors and failed requests) catches 16% of bugged runs. A driver
that completes every flow, combined with each flow's check, catches 85% with no false alarms. My
model currently completes 67% of clean flows, so about a third of its failed flows would still be
false alarms. Every point of flow completion turns directly into usable bug reports, and that is
the number this project aims to raise.

### The gap to large models

![Success against latency on MiniWoB++](docs/img/latency.png)

On the same MiniWoB++ episodes, with the same observations and action choices, the 2B model is
about 100 times faster per step than Claude Haiku 5.5, but it solves 50% of episodes compared with
Haiku's 84%. My goal is to close that gap while keeping the same latency. Haiku's time includes
agent overhead. Outputs from cloud models were used only for evaluation, never as training data.

### The hybrid design: fast decisions, reasoning when unsure

![Escalating uncertain steps to reasoning](docs/img/hybrid.png)

The two halves of the hybrid have been tested separately. The router works: the fast path's
confidence identifies its own mistakes well (AUROC 0.88 on held-out steps), and sending the
uncertain steps (about half) to a 27B reasoning model raised held-out MiniWoB++ success from 48%
to 64%. The weak link is the slow path at 2B. The model's own reasoning tends to fail on the same
steps as its fast decisions, so routing to it gained less than one point, and a looped reasoning
variant I trained locally made results worse.

I expect reasoning to matter more as the training and evaluation scenarios expand toward longer
flows, unfamiliar apps and subtle bugs, where a single glance at the screen is not enough. The
final system will keep the fast path for routine steps and use a reasoning path, trained on the
factory's verified outcomes and possibly running on a larger model, for the steps that need it.

## Why compute is now the bottleneck

### The local GPU forces 4-bit training

![The same model loaded in 4-bit, 8-bit and bf16](docs/img/precision.png)

With 8 GB of memory, I can only fine-tune this model with its weights stored in 4-bit (QLoRA).
Loaded in bf16, the same model scores 6.8 points higher on TestBench than in 4-bit (paired
interval [−4.9, +16.7]; on an earlier 62-run subset the gap was +12.9 [+1.7, +23.6]). An adapter
trained on a 4-bit base also cannot be moved to a higher-precision base afterwards, since it loses
5.5 points. Getting this gain requires training in bf16 on a larger GPU.

### Inexpensive local changes have been explored

![Experiments against the control](docs/img/experiments.png)

Every change that fit on the local GPU landed within the control's interval: longer training,
more generated apps, three rounds of self-training, averaging adapters, and a guard against
repeating actions that changed nothing. A looped "think longer" variant made results worse. The
next gains need work the local GPU cannot run: bf16 training, reinforcement learning against the
factory's checks, and a larger backbone.

### Cloud runs are now inexpensive

![Training step time on an H100](docs/img/training_speed.png)

I cut training time in half by grouping examples of similar length into the same batch (padding
fell from 51% to 28% of tokens) and by switching to FlashAttention-3. A full training run now
takes about 35 minutes on one H100, roughly $3, and a full evaluation (factory, factory v2 and
TestBench) takes about 15 minutes on an L4, roughly $0.50. My last four cloud runs stopped partway
through when my credit ran out.

## What funding would support

| Work | Purpose | Estimated GPU time |
|---|---|---|
| Retrain the current recipe in bf16, with 3 seeds per variant | Capture the precision gain and separate real effects from noise | about 25 H100-hours |
| Reinforcement learning on the app factory (GRPO, with the factory's checks as the reward), for both the fast path and the reasoning path | Let the model learn from its own mistakes, and train reasoning that actually fixes the steps the fast path gets wrong | about 150 H100-hours |
| Grow the app factory from 252 to about 2,000 apps | Cover more kinds of interfaces; the factory is what doubled success | mostly CPU, about 20 H100-hours to train on it |
| Train a 4B backbone alongside the 2B one | Give the reasoning path more capacity, and measure how much model size closes the gap to Haiku | about 40 H100-hours |
| Train a bug-verdict head on paired clean and bugged screens | Catch bugs that flow checks miss, such as wrong values and layout shifts | about 15 H100-hours |
| Evaluate every model on TestBench and the held-out apps | Pair each comparison against a control | about 100 L4-hours |

In total, this is about 250 H100-hours plus evaluations, roughly $1,000 to $1,500 at current cloud
prices, with margin for failed runs.

**What I will release:** the model weights on Hugging Face, TestBench as a standalone benchmark
for UI-testing agents, the app factory with its oracles, and a write-up of what worked and what
did not.

The full record of results, including the negative ones, is in [docs/results.md](docs/results.md).

## Benchmarks

| Benchmark | What it measures |
|---|---|
| **TestBench** (`bench/`) | 8 real MIT-licensed web apps, 287 flow variants with checks, and 102 injected bugs. 237 runs are verifiable; the others have checks that pass partway through a flow or need a page reload. |
| **App factory** (`apps/factory/`) | 252 generated apps with oracle solvers and success checks. 55 apps are held out by name and run with 5 seeds each, and the model must end each episode with DONE. |
| **MiniWoB++** | 20 held-out tasks, as a common reference point. |
| **ScreenSpot-v2 and Mind2Web** | Grounding (91% on a 300-example subset) and offline web navigation. |

All intervals are 95% bootstrap intervals that resample whole flows (TestBench) or whole apps
with their seeds (factory), because the variants and seeds of one task are correlated.

## Training data

- Oracle traces from the app factory, plus DAgger corrections collected by running the model and
  relabeling its states with the oracle.
- MiniWoB++ traces labeled by Qwen3.8-27B (Apache-2.0), an open-weight teacher model.
- Mind2Web training steps.

No outputs from proprietary models (Claude, GPT or Gemini) are used as training targets.

## Repository layout

| Path | Contents |
|---|---|
| `src/ddcu/` | Model wrapper and policies, environments, TestBench and training code |
| `scripts/` | Training (`train_sft.py`), evaluation (`run_testbench.py`, `run_baseline.py`), data collection, comparisons and charts |
| `bench/` | TestBench apps, flows and injected bugs |
| `apps/factory/` | The generated training and held-out apps |
| `modal_app.py` | Cloud training and evaluation on Modal |
| `ops/` | Scripts for running jobs safely on a shared local machine |
| `docs/` | Results log, design notes and research write-ups |

## Running it

```bash
uv sync
# TestBench with the scripted baseline (no model needed)
uv run scripts/run_testbench.py --policy scripted --bugs none
# A trained model, with 4 browsers sharing one model
uv run scripts/run_testbench.py --policy model --allow-local-model \
    --model-id <merged model dir> --adapter <LoRA dir> --bugs none --workers 4
# Redraw the charts from the run files
uv run --with matplotlib python scripts/make_charts.py
```

Datasets, checkpoints and run outputs are not included in the repository because they total tens
of gigabytes. The scripts in `scripts/` rebuild the datasets.

## License

Apache-2.0; see [LICENSE](LICENSE). The TestBench apps keep their own MIT licenses, in each
`bench/apps/<app>/LICENSE`.
