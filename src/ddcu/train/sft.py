"""S3 SFT: LoRA on the LLM so both readouts learn from teacher and self traces.

Batches mix decide, reason and text examples (`sft_data`). Each example's loss is scaled
by its kind's weight and the batch loss is their mean:

- decide: cross-entropy over the choice-label tokens only, at the position right
  after "Answer:". This is exactly the decide readout (`label_readout` softmaxes
  the logits of the label tokens), so training and inference share one
  distribution, and no gradient is spent pushing down tokens the readout never
  reads. S4 calibration works on this same restricted distribution.
- reason: full-vocabulary cross-entropy over the assistant tokens (reasoning,
  `Answer: <label>`, <|im_end|>), averaged per example. Generation samples from the
  full vocabulary, so the full softmax is the right target here.
- text: the same full-vocabulary loss over a replay record's target and <|im_end|>
  (e.g. real-screen grounding in Qwen3-VL's native point format). Its accuracy is
  teacher-forced exact match of every target token.

`--source-weights teacher=1 grounding=0.5` samples training examples with replacement,
weighted by their record's `source` (unlisted sources weigh 1); without it, examples
are shuffled uniformly.

The vision tower and every base weight stay frozen; LoRA adapters go on the language
model's attention and MLP projections. Validation reports decide-label accuracy
and reason answer-token accuracy (label argmax after the gold reasoning) on held-out
episodes, then saves the adapter to `<out_dir>/step<N>/` (`<out_dir>/adapter/` at the end)
and the optimizer and LR-schedule state to `<out_dir>/trainer_state.pt`. A run whose out
dir already has that state resumes from it (a preempted Modal call restarts from
scratch); `--no-resume` starts fresh.

Compression-aware training (`--scorer`): a fraction `compress_prob` of micro-batches
goes through hard visual-token pruning with a frozen S1 TokenScorer (`sft_compress`),
so the model learns on the pruned screens it sees at inference with a scorer.
Validation then also reports every metric on compressed inputs (`compressed_*`).

Looped-workspace training (`--loop-k N`, ECHO pilot): decide examples are read through the
looped workspace (`ddcu.model.loop`, losses in `sft_loop`) for N iterations, or for
K ~ U{1..N} per micro-batch with `--loop-k-random`. The workspace's parameters train with
`--loop-lr` and are saved next to each adapter as `loop.pt`. Validation runs N iterations and
also reports decide accuracy after each one (`decide_acc_k<k>`). `--loop-k 0` (the default)
leaves training exactly as without the loop.
"""

from __future__ import annotations

import argparse
import dataclasses
import itertools
import json
import random
import time
from collections import Counter, defaultdict
from collections.abc import Callable
from contextlib import nullcontext
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path

import torch
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model

from ddcu.model.loop import LoopConfig, LoopWorkspace, capture_context
from ddcu.train.checkpoint import load_scorer, load_trainer_state, restore_training, save_trainer_state, trim_metrics
from ddcu.train.model import load_frozen
from ddcu.train.s1 import _forever, _log
from ddcu.train.sft_compress import compress_batch
from ddcu.train.sft_data import (IGNORE, KINDS, SFTDataset, is_text, load_records, make_loader, parse_source_weights,
                                 source_sampler, split_records)
from ddcu.train.sft_loop import LoopObjective

LORA_TARGETS = r".*language_model.*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)"
# Batch keys that go to the model: full batches carry pixels, compressed ones
# precomputed visual tokens plus position ids (see sft_compress).
MODEL_KEYS = ("input_ids", "attention_mask", "mm_token_type_ids", "pixel_values", "image_grid_thw",
              "position_ids", "mm_encoder_outputs")


@dataclass
class SFTConfig:
    model_id: str = "Qwen/Qwen3-VL-2B-Instruct"
    tiny: bool = False  # tiny random backbone (CPU wiring checks)
    device: str = "cuda"
    traces: list[Path] = field(default_factory=lambda: [Path("data/teacher/traces.jsonl"), Path("data/self/traces.jsonl")])
    data_root: Path = Path(".")  # relative screenshot paths in the records resolve against this
    out_dir: Path = Path("checkpoints/sft/run")
    steps: int = 1000
    batch_size: int = 1
    grad_accum: int = 8
    lr: float = 1e-4
    warmup_steps: int = 50
    weight_decay: float = 0.0
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    decide_weight: float = 1.0  # 0 drops decide examples
    reason_weight: float = 1.0  # 0 drops reason examples
    text_weight: float = 1.0  # 0 drops text (replay) examples
    source_weights: list[str] = field(default_factory=list)  # source=weight pairs for the train sampler
    a11y_dropout: float = 0.2  # chance an example's element list is reduced to indices + centers
    val_percent: int = 10  # held-out (task, seed) episodes
    val_limit: int | None = 200  # val trace records (one example per kind), and as many text records
    grad_checkpointing: bool = True
    checkpoint_every: int = 1  # with grad_checkpointing: recompute every n-th decoder layer only (more memory, less compute)
    attn_implementation: str = "sdpa"  # e.g. kernels-community/flash-attn3 on H100 (no soft keep mask then)
    load_in_4bit: bool = False  # NF4 base weights (QLoRA), for the local 8 GB GPU
    eval_every: int = 200
    # Early stopping: end training after this many validations without a new best val decide
    # accuracy (ties broken by lower decide loss). 0 trains all steps. The best step is always
    # recorded in <out_dir>/best.json.
    patience: int = 0
    log_every: int = 10
    num_workers: int = 2
    group_by_length: bool = True  # batches of similar length (less padding); only with batch size > 1
    seed: int = 0
    scorer: Path | None = None  # frozen S1 TokenScorer checkpoint: enables compression-aware training
    compress_prob: float = 0.5  # with a scorer: fraction of micro-batches trained on pruned screens
    keep_ratio: float = 0.33  # with a scorer: visual tokens kept per image
    resume: bool = True  # continue from <out_dir>/trainer_state.pt when it exists
    # Looped workspace (ddcu.model.loop); loop_k 0 trains the plain decide readout.
    loop_k: int = 0  # iterations per decide example (the maximum with loop_k_random)
    loop_k_random: bool = False  # K ~ U{1..loop_k} per micro-batch
    loop_start: int = 12  # first looped decoder layer
    loop_layers: int = 6  # looped block length
    loop_think: int = 4  # think slots
    loop_evidence: int = 2  # point-evidence slots
    loop_evidence_layer: int = 11  # point evidence pools this layer's output
    loop_deep: bool = True  # supervise every iteration, weights rising with k (else the last only)
    loop_hinge: float = 0.0  # weight of the gold-vs-hardest-negative margin hinge
    loop_margin: float = 1.0
    loop_lr: float = 5e-4  # learning rate of the workspace parameters (slots, injection, gates)


def parse_config(argv: list[str] | None = None) -> SFTConfig:
    """Every SFTConfig field as a flag (underscores -> dashes); bools get --x / --no-x."""
    parser = argparse.ArgumentParser(description="S3 supervised fine-tuning (LoRA)")
    for f in dataclasses.fields(SFTConfig):
        flag = "--" + f.name.replace("_", "-")
        if f.type == "bool":
            parser.add_argument(flag, action=argparse.BooleanOptionalAction, default=f.default)
        elif f.type in ("list[Path]", "list[str]"):
            convert = Path if f.type == "list[Path]" else str
            parser.add_argument(flag, type=convert, nargs="+", default=f.default_factory())
        else:
            base = f.type.split("|")[0].strip()  # "int | None" -> "int"
            convert = {"int": int, "float": float, "str": str, "Path": Path}[base]
            parser.add_argument(flag, type=convert, default=f.default)
    return SFTConfig(**vars(parser.parse_args(argv)))


def add_lora(model, config: SFTConfig):
    lora = LoraConfig(r=config.lora_r, lora_alpha=config.lora_alpha, lora_dropout=config.lora_dropout,
                      target_modules=LORA_TARGETS)
    return get_peft_model(model, lora)


def to_device(batch: dict, device, dtype: torch.dtype) -> dict:
    moved = {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in batch.items()}
    moved["pixel_values"] = moved["pixel_values"].to(dtype)
    moved["label_ids"] = [ids.to(device) for ids in batch["label_ids"]]
    return moved


def loop_config(config: SFTConfig) -> LoopConfig:
    return LoopConfig(config.loop_start, config.loop_layers, config.loop_think, config.loop_evidence,
                      config.loop_evidence_layer)


def sft_forward(model, batch: dict, weights: dict[str, float], loop: LoopObjective | None = None,
                iterations: int = 1) -> tuple[torch.Tensor, list[dict]]:
    """Weighted mean loss over the batch, plus per-example loss and answer correctness.

    Batches are left-padded, so every target sits in the last positions; the LM head
    only runs there. With `loop`, decide examples take their loss from `iterations` loop
    iterations instead, and their stats add `correct_k` (each iteration's correctness).
    """
    labels = batch["labels"]
    length = labels.shape[1]
    first = int((labels != IGNORE).any(0).nonzero()[0])  # earliest target position in the batch
    keep = length - first + 1  # logits at positions first-1 .. length-1
    inputs = {k: batch[k] for k in MODEL_KEYS if k in batch}
    with capture_context(model) if loop else nullcontext() as ctx:
        logits = model(**inputs, logits_to_keep=keep).logits[:, :-1].float()  # row j predicts the token at position first + j
    looped = loop.decide_losses(model, ctx, batch, iterations) if loop else {}
    targets = labels[:, first:]

    losses, stats = [], []
    for b, kind in enumerate(batch["kind"]):
        if b in looped:
            loss, correct_k = looped[b]
            losses.append(weights[kind] * loss)
            stats.append({"kind": kind, "loss": loss.item(), "correct": correct_k[-1], "correct_k": correct_k})
            continue
        if kind == "text":  # no choice answer: exact match of every target token
            loss = F.cross_entropy(logits[b], targets[b], ignore_index=IGNORE)
            mask = targets[b] != IGNORE
            correct = bool((logits[b].argmax(-1)[mask] == targets[b][mask]).all())
        else:
            label_ids, target = batch["label_ids"][b], batch["target"][b]
            answer_logits = logits[b, length + batch["answer_offset"][b] - first, label_ids]
            if kind == "decide":
                loss = F.cross_entropy(answer_logits, torch.tensor(target, device=answer_logits.device))
            else:
                loss = F.cross_entropy(logits[b], targets[b], ignore_index=IGNORE)
            correct = int(answer_logits.argmax()) == target
        losses.append(weights[kind] * loss)
        stats.append({"kind": kind, "loss": loss.item(), "correct": correct})
    return torch.stack(losses).mean(), stats


@torch.no_grad()
def evaluate(model, loader, device, dtype, weights: dict[str, float], compress=None,
             loop: LoopObjective | None = None, iterations: int = 1) -> dict:
    """Mean loss and answer accuracy per kind; `compress` (batch -> batch) prunes every batch.
    With `loop`, also decide accuracy after each iteration."""
    was_training = model.training
    model.eval()
    rows = []
    for batch in loader:
        batch = to_device(batch, device, dtype)
        rows += sft_forward(model, compress(batch) if compress else batch, weights, loop, iterations)[1]
    model.train(was_training)
    out = {}
    for kind in weights:
        kind_rows = [r for r in rows if r["kind"] == kind]
        if kind_rows:
            out[f"{kind}_loss"] = sum(r["loss"] for r in kind_rows) / len(kind_rows)
            out[f"{kind}_acc"] = sum(r["correct"] for r in kind_rows) / len(kind_rows)
    looped = [r["correct_k"] for r in rows if "correct_k" in r]
    for k in range(iterations if looped else 0):
        out[f"decide_acc_k{k + 1}"] = sum(c[k] for c in looped) / len(looped)
    return out


def _lr_lambda(config: SFTConfig):
    """Linear warmup, then linear decay to 10% of the peak."""
    def factor(step: int) -> float:
        if step < config.warmup_steps:
            return (step + 1) / config.warmup_steps
        frac = (step - config.warmup_steps) / max(config.steps - config.warmup_steps, 1)
        return 1.0 - 0.9 * frac
    return factor


def _save(model, path: Path, config: SFTConfig, step: int, workspace: LoopWorkspace | None = None) -> None:
    model.save_pretrained(path)
    if workspace is not None:
        workspace.save(path / "loop.pt")
    run = {k: [str(p) for p in v] if isinstance(v, list) else str(v) if isinstance(v, Path) else v
           for k, v in dataclasses.asdict(config).items()}
    (path / "sft_config.json").write_text(json.dumps({**run, "step": step}, indent=2))


def stratified(records: list[dict], limit: int) -> list[dict]:
    """Up to `limit` records taken round-robin across sources, so every source is validated
    (records are loaded file by file, and a plain prefix held only the first file's source)."""
    by_source: dict[str, list[dict]] = defaultdict(list)
    for r in records:
        by_source[r["source"]].append(r)
    for group in by_source.values():
        random.Random(0).shuffle(group)  # many episodes per source, not the first few in file order
    picked = [r for group in itertools.zip_longest(*by_source.values()) for r in group if r is not None]
    return picked[:limit]


def train(config: SFTConfig, on_save: Callable[[], None] | None = None):
    """`on_save` runs after every periodic checkpoint (e.g. a Modal volume commit)."""
    torch.manual_seed(config.seed)
    kind_weights = (config.decide_weight, config.reason_weight, config.text_weight)
    weights = {kind: w for kind, w in zip(KINDS, kind_weights) if w > 0}
    records = load_records(config.traces, config.data_root)
    train_records, val_records = split_records(records, config.val_percent)
    if not train_records:
        raise ValueError(f"no training records in {[str(p) for p in config.traces]}")

    model, processor = load_frozen(config.model_id, config.device, config.tiny, load_in_4bit=config.load_in_4bit)
    if config.attn_implementation != "sdpa":
        if config.scorer:
            raise ValueError("--scorer needs sdpa attention (a float keep mask)")
        model.set_attn_implementation(config.attn_implementation)
    if config.grad_checkpointing:
        model.activation_checkpointing_enable({"use_reentrant": False}, every_n_layers=config.checkpoint_every)
    model = add_lora(model, config)
    model.train()
    compress = None
    if config.scorer:
        scorer, _ = load_scorer(config.scorer, config.device)
        scorer.requires_grad_(False).eval()
        compress = partial(compress_batch, model.get_base_model(), scorer, config.keep_ratio)
    params = [p for p in model.parameters() if p.requires_grad]
    groups = [{"params": params}]
    workspace = loop = None
    if config.loop_k:
        workspace = LoopWorkspace.for_model(model, loop_config(config))
        loop = LoopObjective(workspace, config.loop_deep, config.loop_hinge, config.loop_margin)
        groups.append({"params": list(workspace.parameters()), "lr": config.loop_lr})
    optimizer = torch.optim.AdamW(groups, lr=config.lr, weight_decay=config.weight_decay,
                                  fused=torch.device(config.device).type == "cuda")
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, _lr_lambda(config))
    state = load_trainer_state(config.out_dir) if config.resume else None
    first_step = 0
    if state:
        first_step = state["step"]
        restore_training(state, model, config.out_dir / f"step{first_step}", optimizer, scheduler)
        if workspace is not None:
            workspace.load_state_dict(LoopWorkspace.load(config.out_dir / f"step{first_step}" / "loop.pt", model).state_dict())
        trim_metrics(config.out_dir / "metrics.jsonl", first_step)
        torch.manual_seed(config.seed + first_step)  # a fresh data order instead of replaying the first batches
        print(f"resuming from {config.out_dir / f'step{first_step}'}")
    rng = random.Random(config.seed + first_step)  # compress-or-not draws, separate from the torch RNG
    k_rng = random.Random(config.seed + first_step + 1)  # loop iteration draws, apart from the compress draws

    kinds = tuple(weights)
    with_spans = bool(config.loop_k)
    train_set = SFTDataset(train_records, processor, kinds, config.a11y_dropout, with_spans)
    sampler = None
    if config.source_weights:
        sampler = source_sampler(train_set, parse_source_weights(config.source_weights), config.seed + first_step)
    train_loader = make_loader(train_set, config.batch_size, True, config.num_workers, sampler, config.group_by_length)
    trained = parse_source_weights(config.source_weights) if config.source_weights else {}
    val_traces = stratified([r for r in val_records if not is_text(r) and trained.get(r["source"], 1.0) > 0],
                            config.val_limit)
    val_texts = [r for r in val_records if is_text(r)][:config.val_limit]
    val_loader = make_loader(SFTDataset(val_traces + val_texts, processor, kinds, with_spans=with_spans),
                             config.batch_size, False, config.num_workers)
    batches = _forever(train_loader)
    device, dtype = config.device, model.dtype

    def log_val(step: int) -> dict | None:
        if not len(val_loader.dataset):
            return None
        val = partial(evaluate, model, val_loader, device, dtype, weights, loop=loop, iterations=config.loop_k)
        record = {"step": step, "split": "val", **val()}
        if compress:
            compressed = val(compress=compress)
            record.update({f"compressed_{k}": v for k, v in compressed.items()})
        _log(record, metrics_file)
        return record

    best_file = config.out_dir / "best.json"
    best = json.loads(best_file.read_text()) if state and best_file.exists() else None

    def validate(step: int) -> bool:
        """Validate and checkpoint; returns True when early stopping should end training."""
        nonlocal best
        record = log_val(step)
        _save(model, config.out_dir / f"step{step}", config, step, workspace)
        if record and "decide_acc" in record:
            score = (record["decide_acc"], -record["decide_loss"])
            if best is None or score > tuple(best["score"]):
                best = {"step": step, "score": list(score)}
            best_file.write_text(json.dumps(best))
        save_trainer_state(config.out_dir, step, optimizer, scheduler)
        if on_save:
            on_save()
        stale = (step - best["step"]) // config.eval_every if best else 0
        return config.patience > 0 and stale >= config.patience

    config.out_dir.mkdir(parents=True, exist_ok=True)
    trainable = sum(p.numel() for group in groups for p in group["params"])
    print(f"train {len(train_records)} / val {len(val_records)} records ({len(records)} total), "
          f"kinds {kinds}, {trainable / 1e6:.1f}M trainable params -> {config.out_dir}")
    if sampler:
        mass = Counter()
        for (record, _), w in zip(train_set.items, sampler.weights.tolist()):
            mass[record["source"]] += w
        print("train examples drawn per source: " +
              ", ".join(f"{k} {v / sum(mass.values()):.0%}" for k, v in sorted(mass.items())))
    if compress:
        print(f"compressing {config.compress_prob:.0%} of micro-batches to keep ratio {config.keep_ratio} "
              f"with scorer {config.scorer}")
    if workspace is not None:
        k = f"U{{1..{config.loop_k}}}" if config.loop_k_random else config.loop_k
        print(f"looped workspace {workspace.config}, K {k}, deep {config.loop_deep}, hinge {config.loop_hinge}")
    loop_ks = []
    data_wait = 0.0  # seconds spent waiting for batches since the last log row
    oom_skipped = 0  # steps redrawn after running out of GPU memory
    with open(config.out_dir / "metrics.jsonl", "a") as metrics_file:
        if not state:
            log_val(0)
        start = time.perf_counter()
        step = first_step
        for step in range(first_step + 1, config.steps + 1):
            while True:
                optimizer.zero_grad(set_to_none=True)
                rows, total = [], 0.0
                try:
                    for _ in range(config.grad_accum):
                        waited = time.perf_counter()
                        batch = to_device(next(batches), device, dtype)
                        data_wait += time.perf_counter() - waited
                        if compress and rng.random() < config.compress_prob:
                            batch = compress(batch)
                        iterations = k_rng.randint(1, config.loop_k) if config.loop_k_random else config.loop_k
                        loop_ks.append(iterations)
                        loss, stats = sft_forward(model, batch, weights, loop, iterations)
                        (loss / config.grad_accum).backward()
                        total += loss.item() / config.grad_accum
                        rows += stats
                    break
                except torch.OutOfMemoryError:
                    # A rare long example on a capped shared GPU (DDCU_GPU_FRACTION): drop this
                    # step's batches and draw new ones rather than crash and lose the run.
                    batch = loss = None
                    torch.cuda.empty_cache()
                    oom_skipped += 1
                    print(f"step {step}: CUDA out of memory, redrawing the step's batches ({oom_skipped} so far)")
            torch.nn.utils.clip_grad_norm_([p for group in groups for p in group["params"]], 1.0)
            optimizer.step()
            scheduler.step()

            if step % config.log_every == 0 or step == config.steps:
                record = {"step": step, "split": "train", "loss": total, "lr": scheduler.get_last_lr()[0],
                          "sec_per_step": (time.perf_counter() - start) / (step - first_step),
                          "data_wait_per_step": data_wait / config.log_every}
                data_wait = 0.0
                for kind in kinds:
                    kind_rows = [r for r in rows if r["kind"] == kind]
                    if kind_rows:
                        record[f"{kind}_loss"] = sum(r["loss"] for r in kind_rows) / len(kind_rows)
                if loop is not None:
                    record["loop_k"] = sum(loop_ks) / len(loop_ks)
                loop_ks.clear()
                if torch.cuda.is_available() and device.startswith("cuda"):
                    record["max_mem_gib"] = torch.cuda.max_memory_allocated() / 2**30
                    record["oom_skipped"] = oom_skipped
                _log(record, metrics_file)
            if (step % config.eval_every == 0 or step == config.steps) and validate(step):
                print(f"early stop at step {step}: no better val since step {best['step']}")
                break
    _save(model, config.out_dir / "adapter", config, step, workspace)
    return model
