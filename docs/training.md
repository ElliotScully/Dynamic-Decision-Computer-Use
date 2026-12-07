# Training: S1 screen-tokenizer distillation

S1 trains only the `TokenScorer` (SPEC §3.2, §4; design in `docs/screen_tokenizer.md`).
The backbone stays frozen. The student is the same model with soft-pruned visual tokens,
and it has to match the full-token teacher's next-token distribution on the decide
prompt. A λ penalty on the mean keep probability pushes it to drop tokens.

Code: `src/ddcu/train/` (`data.py`, `model.py`, `s1.py`, `evaluate.py`, `checkpoint.py`).
Scripts: `scripts/collect_screens.py`, `scripts/train_s1.py`, `scripts/eval_s1.py`.
Modal: `modal_app.py`. Tests: `tests/test_train_s1.py` (tiny random backbone, CPU).

## Data

```
uv run python scripts/collect_screens.py --split train --per-task 80   # ~2030 obs, ~3.5 min
uv run python scripts/collect_screens.py --split val --per-task 12     # ~320 obs, ~40 s
```

The script rolls out RandomPolicy on the 25 v1 tasks. With probability 0.3 it types a
random text option into a random field instead of clicking. Each non-terminal step is
saved as `data/screens/<split>/<task>_<seed>_<step>.{png,json}`, the same format as
`data/samples`. Train seeds come from [0, 900) and val seeds from [900, 1000). The
baselines evaluate on seeds 1000 and up. Episodes are saved whole, so `<task>_<seed>_<k>`
and `<task>_<seed>_<k+1>` form a consecutive pair for delta-encoding work.

## What a step does

1. Every observation is encoded with the decide prompt (`prompts.decide_messages`,
   pre-filled up to "Answer:"), so S1 distills exactly what the decide head reads.
   Batches are left-padded, which puts "Answer:" at position -1 in every row.
2. The vision tower runs once. The teacher is the frozen model on full tokens. The
   student is the same model with a log(p_j) attention bias per visual token
   (`soft_inputs`).
3. The loss is KL(teacher ‖ student) at up to `--max-targets` (64) text positions after
   the image. The "Answer:" position is always one of them. Adding
   `--hidden-weight` turns on a hidden-state MSE term. The token penalty is
   `--token-weight` × mean keep probability. The LM head runs only at the target
   positions, which keeps full-vocabulary logits small.
4. The Gumbel-sigmoid temperature anneals exponentially from `--temp-start` (1.0) to
   `--temp-end` (0.1), moving the soft mask toward the hard top-k used at inference.
5. Every `--eval-every` steps, validation runs the hard path (`compress_inputs`) with
   `--keep-ratio` (default 0.33, about 43 of 130 tokens, a 3× cut) or `--keep-threshold`.
   It logs label agreement and label KL against the full model, then saves
   `scorer_step<N>.pt`.

Logs are printed to stdout and appended to `<out-dir>/metrics.jsonl`. The step-0 val
row uses the untrained scorer. All its logits are equal, so top-k picks an arbitrary
subset; compare against the random baseline in `eval_s1.py`, not against step 0.

## Local runs

CPU wiring check (tiny random backbone, real processor and screens):

```
uv run python scripts/train_s1.py --tiny --device cpu --steps 8 --batch-size 2 --grad-accum 2 \
    --grad-checkpointing --train-limit 64 --val-limit 16 --eval-every 4 --log-every 2 \
    --out-dir checkpoints/s1/tiny
uv run python scripts/eval_s1.py checkpoints/s1/tiny/scorer_last.pt --tiny --device cpu --limit 32
```

Real-model smoke run on the 8 GB GPU. The bf16 weights take about 4.3 GB, and gradient
checkpointing keeps the student's activations small:

```
uv run python scripts/train_s1.py --steps 50 --batch-size 2 --grad-accum 2 --grad-checkpointing \
    --val-limit 64 --eval-every 25 --log-every 5 --out-dir checkpoints/s1/smoke
uv run python scripts/eval_s1.py checkpoints/s1/smoke/scorer_last.pt --limit 64 --batch-size 2
```

Check `max_mem_gib` and `sec_per_step` in the log before sizing a Modal run.

`eval_s1.py` reports, for the learned scorer and for random pruning at the same kept
fraction: visual tokens kept per image, argmax-label agreement with the full model, and
mean KL(full ‖ pruned) over the label distribution.

## Modal

```
uv run modal setup                                          # once: auth
uv run modal run modal_app.py::upload                       # data/screens -> volume "ddcu"
uv run modal run modal_app.py::train --run s1-a \
    --flags "--steps 2000 --batch-size 8 --eval-every 250 --token-weight 0.05"
uv run modal run modal_app.py::evaluate --run s1-a --keep-ratio 0.33
uv run modal run modal_app.py::evaluate --run s1-a --keep-threshold 0.5
uv run modal volume get ddcu checkpoints/s1/s1-a checkpoints/s1/
```

- The image is `debian_slim` (Python 3.12) plus `uv sync --frozen` from `pyproject.toml`
  and `uv.lock`, which installs the cu130 torch wheels. Modal hosts run a driver of 580
  or newer (CUDA 13.x), so cu130 works there. `ddcu` is added as local source.
- The volume `ddcu` holds `/vol/hf` (HF cache: the model downloads once, about 4.5 GB),
  `/vol/data/screens`, and `/vol/checkpoints/s1/<run>`.
- GPU: the default is `A100-40GB`. Pass `--gpu H100` or `--gpu A100-80GB` to change it.
  Timeouts are 6 h for training and 1 h for evaluation.
- `--flags` takes any `scripts/train_s1.py` flags. `--data-dir` and `--out-dir` are
  always set to the volume.

### Cost

Modal list prices (modal.com/pricing, checked 2026-12-01), billed per second:

| GPU | $/h |
|---|---|
| H100 | 4.29 |
| A100 80 GB | 2.69 |
| A100 40 GB | 2.19 |
| L40S | 1.99 |

CPU ($0.047 per core-hour) and memory ($0.008 per GiB-hour) add a few cents per hour.
The Starter plan includes $30 of credit per month.

The 2B bf16 backbone needs well under 40 GB, so the A100 40 GB is the cheapest fit.
The step time is not measured yet. If a batch-8 step takes about 1 s on an A100, a
2000-step run plus evaluation takes about 40 min, roughly $1.50. That is well inside
the ~$10 S1 budget. Replace this estimate with `sec_per_step` from the first real run.
The first container also spends a few minutes building the image and downloading the
model.

# Training: S2 GUI mid-training

S2 makes the backbone's representations GUI-aware before SFT (SPEC §3.3 Box, §3.6, §4).
All labels come free from the saved DOM candidates. LoRA trains on the LLM's projections,
together with two new heads in `src/ddcu/model/heads.py`. The vision tower and all other
backbone weights stay frozen.

Code: `src/ddcu/train/` (`s2_data.py`, `s2_model.py`, `s2.py`), `src/ddcu/model/heads.py`.
Scripts: `scripts/train_s2.py`, `scripts/eval_grounding.py`. Modal: `modal_app.py::s2`.
Tests: `tests/test_heads.py`, `tests/test_s2.py` (tiny random backbone, CPU).

## Visual tokens and pixels

The processor resizes the whole screenshot to (16·h, 16·w) pixels, where
`image_grid_thw` = (1, h, w). It cuts 16 px patches, and the merger fuses each 2×2 block
into one LLM token. Merged token i covers row i // (w/2), column i % (w/2) of an
(h/2) × (w/2) grid, in raster order. The resize stretches the full image, so a token
covers a (width / cols) × (height / rows) cell of the original screenshot. A 160×210
MiniWoB screen gives a 13×10 grid with 16 × 16.15 px cells. `TokenGrid` does this
mapping. A test draws a dot at each cell center and checks that the dot lands in that
token's patch group in the processor's `pixel_values`.

With S1 pruning, the LLM sees only the kept tokens. The heads get each visual hidden
state together with its original token index (`s2_model.visual_layout`, from
`CompressedInputs.source_index`), so the pointer chooses among the kept tokens and maps
back to pixels through their original cells.

## Objectives

Each micro-batch comes from one task, drawn with the `--mix-*` probabilities.
`--grad-accum` micro-batches make one optimizer step.

| Task | `--mix-*` | Example | Loss |
|---|---|---|---|
| Grounding | 0.5 | screen + "Where is the button \"Submit\" on the screen? Point to it." | pointer CE + `--offset-weight` (1.0) × offset L1 |
| Parsing | 0.3 | screen + "List the elements…" → `prompts.element_line` per candidate | next-token CE on the answer |
| World model | 0.2 | screen k + task + action text → screen k+1 | `--wm-weight` (1.0) × MSE of the predicted change |

- **Grounding (Box head).** The query is the LLM's last-layer hidden state at the
  assistant header (position -1), and the keys are the visual tokens' hidden states.
  The pointer logit is a scaled dot product of their projections. The CE target is the
  token whose cell contains the bbox center. If pruning dropped that token, the target is
  the nearest kept token. An MLP on [query, token] regresses the center's (x, y) offset
  inside the cell, in [0, 1]. Referring phrases are `the <role> "<text>"` or `"<text>"`
  for elements with text. Unlabelled fields, checkboxes and radios get
  `the <role> next to "<nearest text>"`. Elements with no text that have a CSS hint get
  `the <role> with class "<hint>"`. A phrase that names more than one element on the
  screen is dropped. Train picks a random phrase per element, and val uses the first.
- **Parsing.** The answer is the exact `element_line` list the decide prompt shows,
  truncated to `--max-parse-tokens` (512; 99% of screens need at most about 410).
- **World model.** Screen = mean of the visual tokens' hidden states. Action = the
  hidden state at position -1, after "Action: <text>". The target is the frozen vision
  tower's mean-pooled embedding of screen k+1. The head predicts the change
  `standardize(next) − standardize(current)`, divided by the typical change size
  (`delta_ms`, an EMA of its mean square that is saved with the head). This keeps
  targets O(1) even though consecutive screens are nearly identical. The output layer
  starts at zero, so an untrained head is the copy-current-screen baseline
  (`copy_mse` ≈ 1). `WorldModelHead.error` returns the per-sample error, which the gate
  can later use as an uncertainty feature. The action text names the target by its
  `element_line`, for example `click [4] input_checkbox "" @(16,61)`, built from the
  structured action stored with screen k. Collections without it fall back to screen
  k+1's last `history` line, for example `click input_checkbox ""`, which can't say
  which checkbox. About half of the val pairs have pixel-identical screens: the action
  changed nothing.

## Data

`scripts/collect_screens.py` now also stores the action taken from each observation as
`"action"` in its JSON (`storage.save_observation(obs, stem, action)`, read back with
`storage.load_action`). The world model uses it to name the action's target precisely.
Data collected before this change still trains, with the vaguer history text. To
re-collect:

```
uv run python scripts/collect_screens.py --split train --per-task 80
uv run python scripts/collect_screens.py --split val --per-task 12
```

From the current data (2030 train / 321 val observations), S2 gets 11820 / 1831
grounding examples and 1054 / 173 world-model pairs.

## Runs

```
# CPU wiring check (tiny random backbone)
uv run python scripts/train_s2.py --tiny --device cpu --steps 6 --batch-size 2 --grad-accum 2 \
    --grad-checkpointing --train-limit 200 --val-limit 40 --eval-every 6 --log-every 3 --out-dir checkpoints/s2/tiny
uv run python scripts/eval_grounding.py checkpoints/s2/tiny/last --tiny --device cpu --limit 40

# Real model, local 8 GB GPU smoke run
uv run python scripts/train_s2.py --steps 30 --batch-size 2 --grad-accum 2 --grad-checkpointing \
    --val-limit 32 --eval-every 15 --log-every 5 --out-dir checkpoints/s2/smoke
uv run python scripts/eval_grounding.py checkpoints/s2/smoke/last --limit 64 --batch-size 2

# Modal
uv run modal run modal_app.py::s2 --run s2-a \
    --flags "--steps 2000 --batch-size 8 --grad-accum 2 --grad-checkpointing --eval-every 250"
uv run modal volume get ddcu checkpoints/s2/s2-a checkpoints/s2/
```

Defaults: LoRA rank 16, alpha 32, on q/k/v/o/gate/up/down of the language model. The
LR is 1e-4 for LoRA and 1e-3 for the heads, with gradients clipped at 1.0. Validation
runs every `--eval-every` steps on `--val-limit` val observations. It logs, per task,
the loss plus `grounding/point_acc` (predicted point inside the bbox),
`grounding/token_acc`, `parsing/token_acc`, and `world_model/wm_mse` vs. `copy_mse`. It
then saves `<out-dir>/step<N>/` (`adapter/` for PEFT plus `heads.pt`). The final
checkpoint is `<out-dir>/last/`. Check `max_mem_gib` and `sec_per_step` in the log
before sizing a Modal run.

`eval_grounding.py` reports the same grounding and world-model metrics for a checkpoint,
including `world_model/wm_vs_copy` (below 1 means better than copying). With
`--scorer <S1 scorer> --keep-ratio 0.33`, it also reports `grounding_pruned/*`. That run
uses the S1 hard pruning, with the grounding prompt as the scorer's task text.

## Real screens: ScreenSpot eval and OS-Atlas grounding data

MiniWoB screens are 160×210. Real web, desktop and mobile screenshots are 1–3 MP.
Code: `src/ddcu/data/` (`grounding.py`, `screenspot.py`, `osatlas.py`),
`s2_data.ManifestGroundingDataset`. Scripts: `scripts/eval_screenspot.py`,
`scripts/prepare_grounding.py`. Tests: `tests/test_real_grounding.py`.

Both use one format, a **grounding manifest**: a JSONL file with one example per line
(`image` relative to the file, `phrase`, pixel `bbox`, `platform`, `data_type`, `source`),
next to an `images/` dir. `ManifestGroundingDataset` turns a row into the same item as
MiniWoB grounding. The prompt is `GROUNDING_PROMPT` with the instruction in quotes, for
example `Where is "check the weather" on the screen? Point to it.`, and the target is the
bbox center. The same Box head and loss apply.

**Visual tokens.** The processor scales each screenshot to at most `max_pixels`
(32×32 px per merged token). The default cap is 1024 tokens (`BackboneConfig`), which
MiniWoB never reaches. Real screens use 2048 tokens (`--max-visual-tokens`, both
scripts). ScreenSpot then averages ~1800 tokens per screenshot (max 2040). A 1920×1080
screen becomes a 60×34 grid of ~32 px cells, about the size of a desktop icon. At 1024
tokens the cells are ~45 px. At 4096 tokens, 8 GB is still enough for inference.

**ScreenSpot (eval only, never train on it).** `ddcu.data.screenspot.prepare("v1"|"v2")`
downloads `rootsautomation/ScreenSpot` or `OS-Copilot/ScreenSpot-v2` (both Apache-2.0,
1272 examples each) into `data/screenspot/<version>/` (HF cache: `data/hf`).
`eval_screenspot.py` calls it on first use. It reports the hit rate (predicted point
inside the gt bbox) overall, per platform (mobile/desktop/web), per element type
(text/icon) and per platform × type. `--limit N` takes a fixed random subset (seed 0).
`--text` asks the base model, with no adapter, for `{"point_2d": [x, y]}` in Qwen3-VL's
0–1000 coordinates, as a reference.

```
uv run python scripts/eval_screenspot.py checkpoints/s2/s2-b/last --limit 300 --out runs/screenspot/s2-b.json
uv run python scripts/eval_screenspot.py --text --limit 300            # base model, text coordinates
uv run python scripts/eval_screenspot.py checkpoints/s2/tiny/last --tiny --device cpu --limit 4
```

**Training data: OS-Atlas** (`OS-Copilot/OS-Atlas-data`, license Apache-2.0 on the HF
card). It was chosen over the alternatives for its license and coverage:

- UGround (`osunlp/UGround-V1-Data*`) is CC BY-NC-SA 4.0, which rules out training.
- `showlab/ShowUI-*` cards state no license.
- SeeClick's web data is part of OS-Atlas.

OS-Atlas covers all three platforms. Its instructions are element names or a11y labels
(desktop and web) and referring expressions (UIBert). The underlying screenshots come
from AndroidWorld, Rico/UIBert, the OS-Atlas authors' own Linux/macOS desktops and
FineWeb URLs. The Mind2Web subset is skipped because Mind2Web is an eval set here.
`prepare_grounding.py` streams each source's annotation JSON over HTTP range requests and
pulls only the chosen screenshots out of the multi-GB zips. Records of one screenshot
are merged, since the desktop JSONs split them. It keeps elements with a unique
instruction on the screen that has a letter and ≤120 characters, an on-screen box of at least 4 px and at
most 25% of the screen. It takes up to 3 elements per screenshot and downscales
screenshots to ≤2048 tokens' worth of pixels. Each platform's examples are split evenly
over its sources:

| platform | sources | train | val |
|---|---|---|---|
| mobile | aw_mobile, uibert | 1300 | 100 |
| desktop | linux, macos | 1300 | 100 |
| web | fineweb (first zip shard) | 1300 | 100 |

Val uses other screenshots than train. Output: `data/grounding/osatlas/{train,val}.jsonl`
+ `images/`.

```
uv run python scripts/prepare_grounding.py        # ~3900 train / 300 val
```

**Mixing it into S2.** `--real-dir <dir with train.jsonl/val.jsonl> --mix-real-grounding p`
adds a `real_grounding` task. It uses the same Box loss as MiniWoB grounding, and its
val metrics are logged as `real_grounding/*`. The MiniWoB tasks and their data are
unchanged. Without `--mix-real-grounding`, S2 runs exactly as before.
`--train-limit/--val-limit` also cap the real examples.
`--max-visual-tokens 2048` raises the processor cap; MiniWoB screens are unaffected.
Example for the next S2, from scratch:

```
uv run modal run modal_app.py::s2 --run s2-c --flags "--steps 3000 --batch-size 8 --grad-accum 2 \
    --grad-checkpointing --eval-every 250 --real-dir data/grounding/osatlas --mix-real-grounding 0.3 \
    --mix-grounding 0.35 --mix-parsing 0.2 --mix-world-model 0.15 --max-visual-tokens 2048"
```

Real-screen batches have ~15× more visual tokens than MiniWoB ones. Check `max_mem_gib`
and `sec_per_step` in a short run first, and lower `--batch-size` (raising
`--grad-accum`) if needed.

# Training: S3 supervised fine-tuning

S3 trains LoRA adapters on the language model so both readouts (SPEC §3.3, §3.4) learn
from step-level traces. The vision tower and all base weights stay frozen.

Code: `src/ddcu/train/` (`traces.py`, `sft_data.py`, `sft.py`). Scripts:
`scripts/harvest_traces.py`, `scripts/train_sft.py`. Modal: `modal_app.py::sft`.
Tests: `tests/test_sft.py` (tiny random backbone, CPU).

## Data

Two sources, one record format (the teacher export format, see `ddcu.teacher.export`):

- **teacher**: `data/teacher/traces.jsonl` from `scripts/teacher_export.py`.
- **self**: `data/self/traces.jsonl` from `scripts/harvest_traces.py`. It runs
  AlwaysReasonPolicy on training seeds (default 100–119 for every v1 task; the
  teacher queue uses 0–39) and saves each episode as a session directory under
  `data/self/sessions/<task>_<seed>/`. Export then keeps successful episodes only,
  drops steps that left the screen unchanged (as for the teacher), strips the
  model's final `Answer:` line from the reasoning, and drops steps where generation
  was cut off before an answer.

Every record has a `source` field (`"teacher"` or `"self"`). Screenshot paths are
relative to the repo root; `--data-root` resolves them elsewhere (Modal uses `/vol`).
Validation holds out whole (task, seed) episodes: `crc32("<task>_<seed>") % 100 <
--val-percent` (default 10), the same rule for both sources.

## Examples and losses

Each record gives one example of each kind, built with export's
`decide_sft_messages` / `reason_sft_messages`, so the prompts are the inference prompts.

- **decide**: the decide prompt pre-filled with `Answer:`, followed by the label
  token. The loss is cross-entropy over the choice-label tokens only, at the position
  after "Answer:". This is the exact readout distribution `label_readout` uses, so no
  gradient goes into tokens the readout never reads, and S4 calibrates this same
  distribution.
- **reason**: the reason prompt followed by `<reasoning>\nAnswer: <label><|im_end|>`.
  The loss is full-vocabulary cross-entropy over every assistant token (generation
  samples from the full vocabulary), averaged per example. `<|im_end|>` is a target so
  the model stops after the answer.

The batch loss is the mean of `--decide-weight` × decide loss and `--reason-weight` ×
reason loss over its examples. A weight of 0 drops that kind.

**Accessibility dropout** (`--a11y-dropout`, default 0.2, training only): an example's
element list keeps only each element's index and center, for example
`[2] @(118,112)`. Role, text, hint and checked/focused state are removed. The choices
only name indices and typed text, so they are unchanged, and the center points to
the element in the screenshot. The model has to read the screen to answer. History
lines are left alone.

## Training

LoRA (`--lora-r 16 --lora-alpha 32 --lora-dropout 0.05`) on the q/k/v/o and MLP
projections of the language model, bf16 base weights, AdamW, linear warmup
(`--warmup-steps`) then linear decay to 10% of `--lr` (1e-4), gradient checkpointing
on by default. The LM head runs only over the target span. Every `--eval-every` steps
the run logs val loss and accuracy per kind (decide: label argmax after "Answer:";
reason: label argmax after the gold reasoning) and saves the adapter to
`<out-dir>/step<N>/`. The final adapter goes to `<out-dir>/adapter/`. Metrics are
printed and appended to `<out-dir>/metrics.jsonl`.

**Compression-aware training** (`--scorer <scorer.pt>`, off by default): with a
trained S1 TokenScorer, a `--compress-prob` share of micro-batches (default 0.5; the
whole micro-batch or none of it) is run through hard pruning at `--keep-ratio`
(default 0.33), the same `compress_inputs` path `BackboneConfig(scorer_path=...)` uses
at inference. The scorer stays frozen and gets no gradient; the visual tokens come in
precomputed, so the vision tower is skipped on those batches. Loss targets move to
the compressed positions via `source_index`. Only text tokens carry targets and
pruning never drops text, so the remap is exact and is asserted. Validation then logs
every metric twice: full screens, and pruned screens (`compressed_decide_acc`, ...).
The scorer only sees vision-tower outputs and input embeddings, which LoRA leaves
unchanged, so a scorer trained on the base or the SFT model fits either one.

**Looped-workspace training** (`--loop-k N`, off by default; ECHO pilot,
`docs/research/opus.md` §3, `ddcu.model.loop`). Decide examples are read through a small
workspace instead of the plain readout: 4 think slots, 2 point-evidence slots and the
"Answer:" token R. A block of `--loop-layers` decoder layers from `--loop-start` runs N times
over the workspace only, against the prompt's keys and values from the one plain forward. With
`--loop-k-random`, K is drawn from U{1..N} per micro-batch. The loss is deep-supervised, with
weights proportional to k (`--no-loop-deep` keeps only the last iteration). `--loop-hinge W`
adds W·max(0, `--loop-margin` − (z_gold − max z_negative)). The workspace's own parameters
(slots, the zero-initialised injection A and zero-initialised attention gates) train at
`--loop-lr`. They are saved as `loop.pt` next to each adapter, and `scripts/merge_adapter.py`
copies that file into the merged directory. Reason and text examples keep the plain loss.
Validation runs N iterations and adds `decide_acc_k<k>` for every k. Inference:
`run_baseline.py --policy loop --loop-k 6 [--loop-halt]` and
`eval_mind2web.py --loop-k 6 [--loop-halt]`. With `--loop-halt`, the loop stops once the
argmax has been the same for 2 iterations and the top-2 probability gap is above 0.5.

## Commands

Harvest self traces on the local GPU (needs headless Chrome; ~5–10 s per step with 256
new tokens):

```
uv run scripts/harvest_traces.py --seeds 20                 # 25 tasks x 20 seeds
uv run scripts/harvest_traces.py --seeds 40 --seed-start 100 --tasks login-user enter-text
```

Reruns skip existing episodes and rewrite `data/self/traces.jsonl` from all of them.

CPU wiring check, then an 8 GB GPU smoke run (batch 1):

```
uv run python scripts/train_sft.py --tiny --device cpu --steps 4 --grad-accum 2 \
    --val-limit 4 --eval-every 2 --log-every 1 --num-workers 0 --out-dir checkpoints/sft/tiny
uv run python scripts/train_sft.py --steps 30 --batch-size 1 --grad-accum 4 --warmup-steps 5 \
    --val-limit 16 --eval-every 15 --log-every 5 --out-dir checkpoints/sft/smoke
```

Evaluate an adapter on the eval seeds (results go to `runs/sft/<run>/`):

```
uv run scripts/run_baseline.py --policy decide --adapter checkpoints/sft/smoke/adapter
uv run scripts/run_baseline.py --policy reason --adapter checkpoints/sft/smoke/adapter
```

`BackboneConfig(adapter_path=...)` merges the adapter into the base weights on load,
so every policy and script that takes a Backbone can use the SFT model.

Modal:

```
uv run modal run modal_app.py::upload_traces
uv run modal run modal_app.py::sft --run sft-a --flags "--steps 1500 --batch-size 4 --grad-accum 4"
uv run modal volume get ddcu checkpoints/sft/sft-a checkpoints/sft/
# compression-aware; relative paths resolve on the volume
uv run modal run modal_app.py::sft --run sft-c --flags "--steps 1500 --batch-size 4 --grad-accum 4 \
    --scorer checkpoints/s1/s1-sft-a/scorer_last.pt --compress-prob 0.5 --keep-ratio 0.33"
```

# Training: S4 calibration and learned gate

S4 makes the decide confidence calibrated (SPEC §3.3, §6.4) and trains a gate that
escalates a step to the reason path when the decide answer is likely wrong (SPEC
§3.5, supervised warm start). Everything after labelling runs on CPU in seconds.

Code: `src/ddcu/gate/` (`features.py`, `labels.py`, `calibration.py`, `model.py`,
`routing.py`). Scripts: `scripts/gate_label.py`, `scripts/gate_fit.py`. Policy:
`GatePolicy` in `ddcu.model.policies`. Tests: `tests/test_gate.py` (CPU).

## Labels

Each trace record (teacher or self, `ddcu.teacher.export` format) has a gold choice.
`gate_label.py` runs the SFT model on the record's state and stores one row:

- `decide_correct`: the decide readout's argmax is the gold choice.
- `reason_correct`: the greedy reason path's action is the gold action, so the
  routing curve knows whether escalating would actually help.
- the raw decide label logits (temperature 1) and the gate features.
- the last-layer hidden state at the readout position, in `<out>.hidden.npy`
  (stored for later; the gate does not use it yet, since a 2048-dim input would
  overfit a few hundred states).

Only states the SFT model was not trained on are valid. sft-a saw every record
outside the val split, so `--split val` (default) keeps the held-out episodes
(`crc32("<task>_<seed>") % 100 < --val-percent`, as in S3). Traces on fresh seeds
(`data/teacher/heldout_traces.jsonl`, seeds 600+) use `--split all`. Records whose
choices no longer match the current prompts are skipped and counted.

## Features

`state_features` (shared by labelling and `GatePolicy`), all task-agnostic and
computed from the raw logits, so they do not change with the temperature: max prob,
entropy, normalised entropy, prob margin top1−top2, logit margin, number of
choices, step index, number of candidates and text options, and whether the top
choice is a TYPE or DONE action.

## Calibration

Temperature scaling: one scalar T divides the decide label logits, fitted by
minimising the gold-choice NLL (LBFGS on log T). It never changes the argmax.
`gate_fit.py` reports NLL and ECE (`ddcu.eval.metrics.expected_calibration_error`)
before and after, in-sample and out-of-fold, and writes `temperature.json`.
`BackboneConfig(decide_temperature=T)` applies it in `decide_readout` (default 1.0,
so nothing changes unless set). The reason path's readouts are not scaled.

## Gate

L2-regularised logistic regression on standardised features, predicting P(decide
wrong). It is a linear model because the data is small (a few dozen decide errors);
an MLP would mostly fit noise. Evaluation is 5-fold cross-validation with folds that
hold out whole (task, seed) episodes, and every reported number is out-of-fold.
The saved gate is refit on all rows.

Routing curve: a step escalates when its risk score is at or above a threshold;
its outcome is then `reason_correct`, otherwise `decide_correct`. `gate_fit.py`
compares, at fixed escalation budgets (best accuracy escalating at most that
fraction of steps):

- `raw_conf`: 1 − raw max prob (the S3 threshold cascade),
- `calibrated_conf`: 1 − max prob under the out-of-fold temperature,
- `gate`: out-of-fold P(wrong),
- `random`: expected accuracy when a random fraction escalates,

plus the oracle (escalate exactly where decide is wrong and reason is right), the
AUROC of each score for decide errors, and the raw-confidence < 0.9 cascade point.
The gate threshold maximises `accuracy − --cost × escalated fraction` on the
out-of-fold curve (default cost 0.05: escalating every step must buy 5 points).

Outputs in `--out`: `gate.json` (weights, standardisation, threshold),
`temperature.json`, `report.json` (all numbers and curves).

## Commands

Label on the local GPU (~4.1 GB; the reason path is ~5–10 s per state, so ~1–1.5 h
for both sets; `--no-reason` labels for calibration only in a few minutes):

```
uv run scripts/gate_label.py --traces data/teacher/heldout_traces.jsonl --split all \
    --adapter checkpoints/sft/sft-a/adapter --out data/gate/sft-a_heldout.jsonl
uv run scripts/gate_label.py --adapter checkpoints/sft/sft-a/adapter --out data/gate/sft-a_val.jsonl
```

Fit (CPU), then evaluate the gate and the calibrated cascade in MiniWoB:

```
uv run scripts/gate_fit.py --features data/gate/sft-a_heldout.jsonl data/gate/sft-a_val.jsonl \
    --out checkpoints/gate/sft-a
uv run scripts/run_baseline.py --policy gate --adapter checkpoints/sft/sft-a/adapter \
    --gate checkpoints/gate/sft-a/gate.json --temperature <T from temperature.json>
uv run scripts/run_baseline.py --policy cascade --threshold 0.9 --adapter checkpoints/sft/sft-a/adapter \
    --temperature <T>
```

CPU wiring check (2 states, short generation): add `--device cpu --limit 2
--max-new-tokens 8` to `gate_label.py`.

# Training: S5 reinforcement learning

S5 trains three things at once, on-policy in MiniWoB++: the decide readout, the
reason path's CoT, and a router that picks between them per step. After SFT the
decide path is the stronger one (≈93% step accuracy, ECE 0.02) and the 2B model's
own CoT adds grounding errors (≈90%), so RL has to make reasoning pay off where it
can and learn to skip it where it can't.

Code: `src/ddcu/rl/` (`config.py`, `router.py`, `rollout.py`, `loss.py`, `train.py`),
`scripts/train_rl.py`, Modal `train_rl` in `modal_app.py`.

## Policy

- The backbone is a full model dir (`--model-id checkpoints/merged/sft-a`, from
  `scripts/merge_adapter.py`), optionally with an SFT adapter merged on load
  (`--adapter`). RL trains a fresh LoRA on top (same targets as S3, dropout 0 so
  rollouts and the loss see the same model). The model with that LoRA disabled is
  the frozen KL reference.
- Every step runs the decide readout first. The router (`ddcu.rl.router`) reads
  its last hidden state and the S4 gate features and outputs p(reason). Its logit
  is a fixed prior plus a small MLP whose last layer starts at zero. With
  `--gate gate.json` the prior is the S4 gate shifted by its threshold, so the
  untrained router escalates exactly where the S4 GatePolicy does; without one it
  is the constant `--init-reason-prob`. The router lives on the CPU and never
  backpropagates into the backbone.
- The step samples a path from the router, then an answer: decide samples a label
  from softmax(label logits / `--decide-temperature`); reason samples a CoT with
  plain temperature sampling (no top-k/top-p, so the loss can recompute exact
  log-probs) and reads `Answer: <label>` from it, falling back to the greedy
  conditioned readout when there is none, as at inference.
- Choices come from `prompts.build_choices`, so new action types are trained
  without changes here.

## Rollouts and reward

Each update samples `--groups` (task, seed) pairs (seeds below `--seed-pool`,
1000; evaluation uses 1000+) and runs `--group-size` episodes from each. A group's
episodes start from the same state and run in lockstep: the model acts for each
live episode in turn, then all browsers step in parallel threads (one MiniWoBEnv
per group member). Episodes end as in evaluation: task terminated, DONE, or
`--max-steps`.

    reward = success * (1 - token_cost * generated tokens - step_cost * steps)

with success = miniwob raw reward ≥ 1, `--token-cost 2e-4` (a 150-token reasoning
step costs 0.03) and `--step-cost 0.01`. Costs only discount successes. Charged on
failures as well, they gave every all-failure group a gradient toward the cheapest
failure, i.e. answering DONE early (seen in the first local smoke run). The advantage is reward − group mean;
`--scale-by-std` divides by the group std as in GRPO, but that is off by default
because in groups where every episode succeeds it would blow the small token-cost
differences up to ±1.

## Loss

One gradient step per update on fresh rollouts, so the policy gradient needs no
importance ratio or clipping. Per step, only the path it took is trained:

- decide: −A · log p(sampled label) over the label softmax, plus `--kl-coef` ×
  the exact KL to the reference over the labels;
- reason: −A · mean log p(sampled CoT tokens) (prompt tokens are never targets),
  plus `--kl-coef` × the mean per-token k3 KL estimate;
- router (every step): −A · log p_router(path taken), with its own `--router-lr`.

Losses are averaged over all steps in the update. Steps with zero advantage (every
episode in the group scored the same) carry no gradient and skip the forward and
backward passes, which on easy tasks is most of them.

## Logs and checkpoints

`<out_dir>/metrics.jsonl`, one line per update: success rate, reward, steps and
generated tokens per episode, reason fraction, mean router p(reason), router
entropy and loss, KL per path, gradient norm, rollout and update seconds, peak GPU
memory, and per-group stats (task, seed, successes, reason steps).

Every `--save-every` updates and at the end, `<out_dir>/update<N>/` and
`<out_dir>/last/` hold the RL LoRA (`adapter/`), `router.pt` and `rl_config.json`
(which records the base model and SFT adapter, so evaluation can rebuild the
policy). `--policy rl` evaluates greedily: the router's p(reason) ≥ 0.5, the decide
argmax, greedy CoT.

## Commands

CPU tests (tiny random backbone, stub environment):

```
CUDA_VISIBLE_DEVICES="" uv run pytest tests/test_rl.py
```

Local 8 GB GPU smoke run (headless Chrome, ~4.5 GiB peak; ~5–30 s per update with
2 groups × 4 episodes on one-step tasks):

```
uv run python scripts/train_rl.py --model-id checkpoints/merged/sft-a \
    --gate checkpoints/gate/sft-a/gate.json --tasks click-button click-link focus-text \
    --updates 3 --groups 2 --group-size 4 --max-new-tokens 192 --save-every 3 \
    --out-dir checkpoints/rl/smoke
uv run scripts/run_baseline.py --policy rl --rl-checkpoint checkpoints/rl/smoke/last
```

Modal (GPU + Chrome in one `browser_image` container, L40S by default; paths are
relative to the volume root). The merged SFT model and the gate must be on the
volume first:

```
uv run modal run modal_app.py::script --name merge_adapter.py \
    --args "checkpoints/sft/sft-a/adapter checkpoints/merged/sft-a"
uv run modal volume put ddcu checkpoints/gate/sft-a/gate.json checkpoints/gate/sft-a/gate.json
uv run modal run modal_app.py::rl --run rl-a --flags "--model-id checkpoints/merged/sft-a \
    --gate checkpoints/gate/sft-a/gate.json --updates 100 --groups 8 --group-size 8 --save-every 25"
uv run modal volume get ddcu checkpoints/rl/rl-a checkpoints/rl/
uv run scripts/run_baseline.py --policy rl --rl-checkpoint checkpoints/rl/rl-a/last
```
