# Dynamic Decision Computer Use

A small vision-language model that uses web apps the way a tester does: it looks at the screen,
picks the next action, and says when the task is done. The goal is a model that can drive real
apps to find UI bugs, with the success rate of a model like Claude Haiku but the latency and
cost of a 2B model running on a consumer GPU.

The model is [UI-Venus-1.5-2B](https://huggingface.co/inclusionAI/UI-Venus-1.5-2B) (Qwen3-VL) fine-tuned with
LoRA. Each step it sees a screenshot, the page's interactive elements and its own recent
actions, and picks one of the offered actions (click, type, key press, scroll, DONE) in a single
forward pass: the answer is read off one token, with no generated text. That takes 0.1–0.2 s
per step on an 8 GB RTX 5060.

Everything here was trained on that GPU plus about $100 of cloud time (Modal).

## Results

### Training on generated apps doubled task success

![Training on generated apps doubled task success](docs/img/progress.png)

The app factory is 252 small web apps, each with an oracle that solves it and a check that says
whether it was solved. Its traces gave the model thousands of examples of finishing a task and
saying DONE. Before them, the model kept acting after the goal was reached and often undid its
own work.

### What has and hasn't helped since

![Experiments against the control](docs/img/experiments.png)

Every row starts from the same SFT-f model. Most changes land within the control's 95% interval:
longer training, more generated apps, three rounds of self-training (rejection sampling),
averaging adapters, and a guard against repeating actions that changed nothing. A looped
"think longer" variant made it worse. The largest TestBench gain, though still within the
interval, comes from running the model in full precision (bf16) instead of 4-bit, which leads to
the next chart.

### 4-bit weights trend lower on real apps

![The same model loaded in 4-bit, 8-bit and bf16](docs/img/precision.png)

The 8 GB GPU can only train in 4-bit (QLoRA). Loaded in bf16, the same model scores 6.8 points
higher on TestBench than in 4-bit (paired interval [−4.9, +16.7], so not yet conclusive; on an
earlier 62-run subset the gap was +12.9 [+1.7, +23.6]). An adapter trained on a 4-bit base also
does not transfer to a higher-precision base: it drops 5.5 points. Training in bf16 needs a
larger GPU, which is the main reason this project needs more compute.

### Where it stands against larger models

![Success against latency on MiniWoB++](docs/img/latency.png)

On the same MiniWoB++ episodes, with the same observation and action choices, the 2B model is
about 100 times faster per step than Claude Haiku 5.5 but solves 50% of episodes against Haiku's
84%. Closing that gap at the same latency is the goal. (Haiku's time includes agent overhead.
These cloud outputs were used for evaluation only, never as training data.)

### Training speed

![Training step time on an H100](docs/img/training_speed.png)

Grouping training examples of similar length into the same batch cut padding from 51% to 28% of
tokens, and FlashAttention-3 (through the Hugging Face `kernels` hub) cut the rest. Each cloud
experiment now costs about half as much.

Every result, including the negative ones, is in [docs/results.md](docs/results.md).

## Benchmarks

| Benchmark | What it measures |
|---|---|
| **TestBench** (`bench/`) | 8 real MIT-licensed web apps (TodoMVC, a RealWorld blog, a kanban board, an admin dashboard and others), 287 flow variants with checks, and 102 injected bugs. 237 runs are verifiable: the rest have checks that pass partway through or need a page reload. |
| **App factory** (`apps/factory/`) | 252 generated apps with oracle solvers and success checks. 55 apps are held out by name, run with 5 seeds each; the model must end the episode with DONE. |
| **MiniWoB++** | 20 held-out tasks, as a common reference. |
| **ScreenSpot-v2, Mind2Web** | Grounding (91% on a 300-example subset) and offline web navigation. |

Intervals are 95% bootstrap intervals that resample whole flows (TestBench) or whole apps with
their seeds (factory), since the variants and seeds of one task are correlated.

## Training data

- Oracle traces from the app factory, and DAgger corrections collected by running the model and
  relabeling its states with the oracle.
- MiniWoB++ traces labeled by Qwen3.8-27B (Apache-2.0), an open-weight teacher.
- Mind2Web training steps.

No outputs from proprietary models (Claude, GPT, Gemini) are used as training targets.

## Layout

| Path | Contents |
|---|---|
| `src/ddcu/` | Model wrapper and policies, environments, TestBench, training code |
| `scripts/` | Training (`train_sft.py`), evaluation (`run_testbench.py`, `run_baseline.py`), data harvesting, comparisons, charts |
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
# A trained model, 4 browsers sharing one model
uv run scripts/run_testbench.py --policy model --allow-local-model \
    --model-id <merged model dir> --adapter <LoRA dir> --bugs none --workers 4
# Redraw the charts from the run files
uv run --with matplotlib python scripts/make_charts.py
```

Datasets, checkpoints and run outputs are not in the repository (they are tens of gigabytes);
the scripts in `scripts/` rebuild the datasets.

## Next steps

1. Train adapters in bf16 instead of 4-bit, and test whether the precision gap above holds up
   with trained adapters.
2. Measure bug finding on TestBench's 102 injected bugs, the end goal, against the oracle's
   upper bound.
3. Narrow the gap to Haiku on multi-step tasks, where most failures are stopping too early or
   never stopping.

## License

Apache-2.0, see [LICENSE](LICENSE). The TestBench apps keep their own MIT licenses (in each
`bench/apps/<app>/LICENSE`).
