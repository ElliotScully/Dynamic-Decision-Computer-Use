"""S3 SFT on CPU: self-trace records, example encoding, a11y dropout, LoRA training and adapter loading."""

import json
import shutil
from dataclasses import replace

import pytest
import torch
from PIL import Image

from ddcu.data.grounding import point_answer, point_prompt
from ddcu.env.storage import observation_to_dict
from ddcu.model import prompts
from ddcu.model.backbone import Backbone, BackboneConfig, encode_messages, load_processor
from ddcu.model.loop import LoopConfig, LoopWorkspace
from ddcu.model.synthetic import synthetic_observation
from ddcu.teacher.export import record_observation, write_jsonl
from ddcu.train import sft_data
from ddcu.train.model import tiny_qwen3vl
from ddcu.train.s2_data import _user
from ddcu.screen_tokenizer.pruner import TokenScorer
from ddcu.train.sft import SFTConfig, add_lora, evaluate, sft_forward, train
from ddcu.train.sft_compress import compress_batch
from ddcu.train.sft_loop import LoopObjective
from ddcu.train.traces import self_records, write_episode
from ddcu.types import Action, ActionType, Decision, EpisodeResult

TEACHER_KEYS = {"task", "group", "seed", "step", "screenshot", "observation", "choices", "label",
                "action", "reasoning", "success", "reward", "source"}


@pytest.fixture(scope="module")
def processor():
    return load_processor(BackboneConfig())


def _decision(action: Action, reasoning: str) -> Decision:
    return Decision(action=action, confidence=1.0, path="reason", reasoning=reasoning)


@pytest.fixture(scope="module")
def records(processor, tmp_path_factory):
    """One successful and one failed fake rollout, harvested and reloaded from JSONL."""
    root = tmp_path_factory.mktemp("self")
    submit = synthetic_observation("Click the Submit button.")
    enter = synthetic_observation('Enter "Alice" in the text box.', text_options=["Alice"])
    finish = synthetic_observation("Press done.")
    steps = [
        # Step 0 leaves the screen unchanged (step 1 shows the same screen): dropped.
        (submit, _decision(Action(ActionType.CLICK, candidate=1), "Cancel first.\nAnswer: B")),
        (replace(submit, step=1), _decision(Action(ActionType.CLICK, candidate=2), "Submit is [2].\nAnswer: C")),
        # Cut off before an Answer line: dropped.
        (replace(enter, step=2), _decision(Action(ActionType.TYPE, candidate=0, text="Alice"), "The field is")),
        (replace(finish, step=3), _decision(Action(ActionType.DONE), "All done.\nAnswer: E")),
    ]
    write_episode(root / "sessions/click-button_3", steps, EpisodeResult("click-button", 3, 1.0, True, []),
                  processor.tokenizer, max_steps=10)
    write_episode(root / "sessions/click-button_4", steps[:1], EpisodeResult("click-button", 4, 0.0, False, []),
                  processor.tokenizer, max_steps=10)
    write_jsonl(self_records(root / "sessions"), root / "traces.jsonl")
    return sft_data.load_records([root / "traces.jsonl", root / "missing.jsonl"])


def test_self_records_use_the_teacher_format(records):
    assert [(r["seed"], r["step"], r["label"]) for r in records] == [(3, 1, "C"), (3, 3, "E")]
    assert all(set(r) == TEACHER_KEYS and r["source"] == "self" for r in records)
    assert records[0]["reasoning"] == "Submit is [2]."
    assert records[0]["observation"] == observation_to_dict(replace(synthetic_observation(), step=1))


def test_decide_example_targets_only_the_label_token(processor, records):
    record = records[0]
    example = sft_data.encode_example(processor, record, "decide")
    targets = (example["labels"] != sft_data.IGNORE).nonzero().flatten().tolist()
    assert targets == [example["input_ids"].numel() - 1]
    assert example["label_ids"][example["target"]] == example["input_ids"][-1]

    # Everything before the label is exactly the decide readout's input.
    obs = record_observation(record)
    choices = prompts.build_choices(obs, processor.tokenizer)
    readout = encode_messages(processor, prompts.decide_messages(obs, choices), continue_final_message=True)
    assert torch.equal(example["input_ids"][:-1], readout["input_ids"][0])


def test_reason_example_targets_the_whole_assistant_turn(processor, records):
    record = records[0]
    example = sft_data.encode_example(processor, record, "reason")
    mask = example["labels"] != sft_data.IGNORE
    start = int(mask.nonzero()[0])
    assert mask[start:].all()
    target_text = processor.tokenizer.decode(example["input_ids"][start:])
    assert target_text == f"Submit is [2].\n{prompts.ANSWER_PREFIX} C<|im_end|>"

    # Everything before the targets is exactly the reason path's generation prompt.
    obs = record_observation(record)
    prompt = encode_messages(processor, prompts.reason_messages(obs, prompts.build_choices(obs, processor.tokenizer)))
    assert torch.equal(example["input_ids"][:start], prompt["input_ids"][0])


def test_a11y_dropout_hides_element_text_but_keeps_choices(processor, records):
    record = records[0]
    full = sft_data.encode_example(processor, record, "reason")
    hidden = sft_data.encode_example(processor, record, "reason", hide_elements=True)

    obs = record_observation(record)
    messages = sft_data.hide_element_text(prompts.reason_messages(obs, prompts.build_choices(obs, processor.tokenizer)),
                                          obs.candidates)
    text = messages[0]["content"][1]["text"]
    elements = text.split("Elements on screen:\n")[1].split("\n\nChoices:")[0]
    assert elements.splitlines() == ["[0] @(80,75)", "[1] @(40,112)", "[2] @(118,112)", "[3] @(40,152)"]
    choices_text = "\n".join(f"{c['label']}: {c['description']}" for c in record["choices"])
    assert f"Choices:\n{choices_text}\n\n" in text

    assert hidden["input_ids"].numel() < full["input_ids"].numel()
    assert torch.equal(hidden["label_ids"], full["label_ids"]) and hidden["target"] == full["target"]
    n = int((full["labels"] != sft_data.IGNORE).sum())  # same assistant targets
    assert torch.equal(hidden["labels"][-n:], full["labels"][-n:])


def _batch(processor, records):
    items = [sft_data.encode_example(processor, records[0], "decide"),
             sft_data.encode_example(processor, records[1], "reason", hide_elements=True)]
    return sft_data.collate(items, processor.tokenizer.pad_token_id)


def test_lora_steps_reduce_loss_on_fixed_batch(processor, records):
    torch.manual_seed(0)
    model = add_lora(tiny_qwen3vl().requires_grad_(False), SFTConfig(lora_dropout=0.0)).train()
    assert not any("visual" in name for name, p in model.named_parameters() if p.requires_grad)
    batch = _batch(processor, records)
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-2)

    losses = []
    for _ in range(5):
        loss, stats = sft_forward(model, batch, {"decide": 1.0, "reason": 1.0})
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
    assert [s["kind"] for s in stats] == ["decide", "reason"]
    assert losses[-1] < losses[0]


def _lora_model():
    torch.manual_seed(0)
    return add_lora(tiny_qwen3vl().requires_grad_(False), SFTConfig(lora_dropout=0.0))


def _scorer():
    torch.manual_seed(1)
    return TokenScorer(hidden_size=64, inner_size=32).requires_grad_(False)


WEIGHTS = {"decide": 1.0, "reason": 1.0}


@torch.no_grad()
def test_full_keep_compression_gives_the_uncompressed_loss(processor, records):
    model = _lora_model().eval()
    batch = _batch(processor, records)
    compressed = compress_batch(model.get_base_model(), _scorer(), 1.0, batch)
    full_loss, full_stats = sft_forward(model, batch, WEIGHTS)
    loss, stats = sft_forward(model, compressed, WEIGHTS)
    torch.testing.assert_close(loss, full_loss, atol=1e-4, rtol=1e-4)
    assert [s["correct"] for s in stats] == [s["correct"] for s in full_stats]


def test_pruned_batch_keeps_every_target_token(processor, records):
    batch = _batch(processor, records)
    compressed = compress_batch(_lora_model().get_base_model(), _scorer(), 0.25, batch)
    image = processor.tokenizer.convert_tokens_to_ids(processor.image_token)
    assert (compressed["input_ids"] == image).sum() < (batch["input_ids"] == image).sum() / 2
    for b in range(2):
        before, after = batch["labels"][b], compressed["labels"][b]
        assert torch.equal(after[after != sft_data.IGNORE], before[before != sft_data.IGNORE])
        assert torch.equal(compressed["input_ids"][b][after != sft_data.IGNORE], after[after != sft_data.IGNORE])
        offset = batch["answer_offset"][b]
        assert compressed["input_ids"][b, offset] == batch["label_ids"][b][batch["target"][b]]


def test_lora_steps_reduce_compressed_loss(processor, records):
    model, scorer = _lora_model().train(), _scorer()
    batch = _batch(processor, records)
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-2)
    losses = []
    for _ in range(5):
        loss, _ = sft_forward(model, compress_batch(model.get_base_model(), scorer, 0.25, batch), WEIGHTS)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
    assert losses[-1] < losses[0]
    assert all(p.grad is None for p in scorer.parameters())


def test_saved_adapter_loads_into_backbone_with_same_logits(processor, records, tmp_path):
    base_dir, adapter_dir = tmp_path / "base", tmp_path / "adapter"
    tiny_qwen3vl().to(torch.bfloat16).save_pretrained(base_dir)
    processor.save_pretrained(base_dir)

    model = add_lora(Backbone(BackboneConfig(model_id=str(base_dir), device="cpu")).model, SFTConfig())
    for name, param in model.named_parameters():
        if "lora_B" in name:  # B starts at zero; make the adapter change the outputs
            torch.nn.init.normal_(param, std=0.5)
    model.eval().save_pretrained(adapter_dir)

    batch = _batch(processor, records)
    inputs = {k: batch[k] for k in ("input_ids", "attention_mask", "mm_token_type_ids", "image_grid_thw")}
    inputs["pixel_values"] = batch["pixel_values"].to(torch.bfloat16)
    with torch.no_grad():
        trained = model(**inputs).logits.float()
        with model.disable_adapter():
            base = model(**inputs).logits.float()
        loaded = Backbone(BackboneConfig(model_id=str(base_dir), device="cpu", adapter_path=str(adapter_dir)))
        reloaded = loaded.model(**inputs).logits.float()

    tolerance = 0.05 * (trained - base).abs().max()
    assert (reloaded - trained).abs().max() < tolerance


# --- text (replay) records -----------------------------------------------------

@pytest.fixture(scope="module")
def text_record(records, tmp_path_factory):
    """A grounding replay record with a root-relative image path, reloaded from JSONL."""
    root = tmp_path_factory.mktemp("replay")
    (root / "data").mkdir()
    shutil.copy(records[0]["screenshot"], root / "data/screen.png")
    record = {"kind": "text", "image": "data/screen.png", "prompt": point_prompt("the  Submit\nbutton"),
              "target": point_answer((100, 60, 140, 80), (160, 210)), "source": "grounding", "task": "osatlas/x"}
    write_jsonl([record], root / "grounding.jsonl")
    [loaded] = sft_data.load_records([root / "grounding.jsonl"], data_root=root)
    return loaded


def test_text_example_targets_exactly_the_target_and_im_end(processor, text_record):
    assert text_record["target"] == '{"point_2d": [750, 333]}'
    example = sft_data.encode_example(processor, text_record, "text")
    mask = example["labels"] != sft_data.IGNORE
    start = int(mask.nonzero()[0])
    assert mask[start:].all()
    assert processor.tokenizer.decode(example["input_ids"][start:]) == '{"point_2d": [750, 333]}<|im_end|>'

    # The prompt is exactly what the ScreenSpot text eval feeds the model.
    image = Image.open(text_record["image"]).convert("RGB")
    prompt = 'Point to "the Submit button" in this screenshot. Answer only with JSON: {"point_2d": [x, y]}'
    eval_inputs = encode_messages(processor, [_user(image, prompt)])
    assert torch.equal(example["input_ids"][:start], eval_inputs["input_ids"][0])


def test_text_records_train_alongside_traces_and_survive_compression(processor, records, text_record):
    dataset = sft_data.SFTDataset([records[0], text_record], processor)
    assert [kind for _, kind in dataset.items] == ["decide", "reason", "text"]
    assert not sft_data.is_val(text_record, 0) and sft_data.is_val(text_record, 100)

    batch = sft_data.collate([sft_data.encode_example(processor, records[0], "decide"),
                              sft_data.encode_example(processor, text_record, "text")],
                             processor.tokenizer.pad_token_id)
    model = _lora_model().eval()
    compressed = compress_batch(model.get_base_model(), _scorer(), 0.25, batch)
    before, after = batch["labels"][1], compressed["labels"][1]
    assert torch.equal(after[after != sft_data.IGNORE], before[before != sft_data.IGNORE])
    weights = {**WEIGHTS, "text": 1.0}
    with torch.no_grad():
        loss, stats = sft_forward(model, compressed, weights)
    assert torch.isfinite(loss) and [s["kind"] for s in stats] == ["decide", "text"]


def test_source_weights_set_sampling_rates(processor, records, text_record):
    dataset = sft_data.SFTDataset([records[0]] * 50 + [text_record] * 50, processor)  # 100 self / 50 text examples
    weights = sft_data.parse_source_weights(["self=1", "grounding=0.5"])
    sampler = sft_data.source_sampler(dataset, weights, seed=0)
    drawn = [dataset.items[i][0]["source"] for _ in range(20) for i in sampler]
    share = drawn.count("grounding") / len(drawn)
    assert abs(share - 25 / 125) < 0.03  # 50 * 0.5 of 100 * 1 + 50 * 0.5
    with pytest.raises(ValueError):
        sft_data.source_sampler(dataset, {"mind2web": 1.0})


def test_training_resumes_from_the_last_checkpoint(records, tmp_path):
    write_jsonl(records, tmp_path / "traces.jsonl")
    config = SFTConfig(tiny=True, device="cpu", traces=[tmp_path / "traces.jsonl"], out_dir=tmp_path / "run",
                       steps=2, grad_accum=1, warmup_steps=1, eval_every=2, log_every=1, num_workers=0,
                       grad_checkpointing=False)
    train(config)
    with open(config.out_dir / "metrics.jsonl", "a") as f:  # logged after step 2, then preempted
        f.write(json.dumps({"step": 3, "split": "train"}) + "\n")

    train(replace(config, steps=4))
    records = [json.loads(line) for line in (config.out_dir / "metrics.jsonl").read_text().splitlines()]
    assert [r["step"] for r in records if r["split"] == "train"] == [1, 2, 3, 4]
    state = torch.load(config.out_dir / "trainer_state.pt", weights_only=True)
    assert state["step"] == 4 and state["scheduler"]["last_epoch"] == 4
    assert all(int(s["step"]) == 4 for s in state["optimizer"]["state"].values())  # Adam moments carried over



def test_training_stops_early_when_val_stops_improving(records, tmp_path):
    episodes = [{**r, "seed": seed} for seed in range(40) for r in records]  # some (task, seed) land in val
    write_jsonl(episodes, tmp_path / "traces.jsonl")
    config = SFTConfig(tiny=True, device="cpu", traces=[tmp_path / "traces.jsonl"], out_dir=tmp_path / "run",
                       steps=6, grad_accum=1, warmup_steps=1, eval_every=1, log_every=1, num_workers=0,
                       grad_checkpointing=False, lr=0.0, patience=2)  # lr 0: val never improves
    train(config)
    logged = [json.loads(line) for line in (config.out_dir / "metrics.jsonl").read_text().splitlines()]
    assert max(r["step"] for r in logged) == 3  # best at step 1, two stale validations, stop
    assert json.loads((config.out_dir / "best.json").read_text())["step"] == 1
    assert (config.out_dir / "adapter").is_dir()

# --- looped workspace (ECHO pilot) ---------------------------------------------

TINY_LOOP = dict(loop_start=0, loop_layers=1, loop_evidence_layer=0)  # block = layer 0, coda = layer 1


def test_loop_k1_gives_the_plain_decide_loss_on_a_padded_batch(processor, records):
    model = _lora_model().eval()
    items = [sft_data.encode_example(processor, records[0], "reason"),  # longer, so the decide row is padded
             sft_data.encode_example(processor, records[0], "decide", hide_elements=True, with_spans=True)]
    batch = sft_data.collate(items, processor.tokenizer.pad_token_id)
    loop = LoopObjective(LoopWorkspace.for_model(model, LoopConfig(start=0, layers=1, evidence_layer=0)))
    with torch.no_grad():
        plain = sft_forward(model, batch, WEIGHTS)[1]
        looped = sft_forward(model, batch, WEIGHTS, loop, iterations=1)[1]
        metrics = evaluate(model, [batch], "cpu", torch.float32, WEIGHTS, loop=loop, iterations=3)
    assert looped[0] == plain[0]  # reason rows keep the plain loss
    assert looped[1]["loss"] == pytest.approx(plain[1]["loss"], abs=1e-5)
    assert {"decide_acc_k1", "decide_acc_k2", "decide_acc_k3"} <= set(metrics)


def test_loop_training_saves_and_resumes_the_workspace(records, tmp_path):
    write_jsonl(records, tmp_path / "traces.jsonl")
    config = SFTConfig(tiny=True, device="cpu", traces=[tmp_path / "traces.jsonl"], out_dir=tmp_path / "run",
                       steps=2, grad_accum=2, warmup_steps=1, eval_every=2, log_every=1, num_workers=0,
                       loop_k=3, loop_k_random=True, loop_hinge=1.0, **TINY_LOOP)
    train(config)
    saved = torch.load(config.out_dir / "adapter/loop.pt", weights_only=True)
    assert saved["config"]["start"] == 0 and saved["state_dict"]["gates"].abs().sum() > 0  # the gates trained
    assert saved["state_dict"]["inject_up"].abs().sum() > 0

    train(replace(config, steps=3))
    logged = [json.loads(line) for line in (config.out_dir / "metrics.jsonl").read_text().splitlines()]
    assert [r["step"] for r in logged if r["split"] == "train"] == [1, 2, 3]
    assert all(1 <= r["loop_k"] <= 3 for r in logged if r["split"] == "train")


def test_previous_screen_adds_a_half_size_image_before_the_current_one(processor, records, tmp_path):
    record = next(r for r in records if r["step"] > 0)
    prev = tmp_path / "prev.png"
    Image.new("RGB", (160, 210), "white").save(prev)
    with_prev = {**record, "previous_screenshot": str(prev)}
    obs = record_observation(with_prev)
    content = prompts.decide_messages(obs, [])[0]["content"]
    assert [part["type"] for part in content] == ["text", "image", "text", "image", "text"]
    assert content[1]["image"].size == (80, 105)

    plain = sft_data.encode_example(processor, record, "decide")
    both = sft_data.encode_example(processor, with_prev, "decide", hide_elements=True)
    assert both["input_ids"].shape[0] > plain["input_ids"].shape[0]
    assert both["labels"][-1] == plain["labels"][-1]  # same answer token


def test_stratified_validation_takes_every_source():
    from ddcu.train.sft import stratified

    records = [{"source": "teacher", "i": i} for i in range(300)] + [{"source": "factory", "i": i} for i in range(5)]
    picked = stratified(records, 10)
    assert len(picked) == 10 and sum(r["source"] == "factory" for r in picked) == 5


def test_combined_adapter_applies_the_mean_update(tmp_path):
    import json
    import subprocess
    import sys

    from safetensors.torch import load_file, save_file

    name = "base_model.model.layer.q_proj.lora_{}.weight"
    updates = []
    for k in range(3):
        a, b = torch.randn(4, 8), torch.randn(6, 4)
        updates.append(b @ a)
        path = tmp_path / f"a{k}"
        path.mkdir()
        save_file({name.format("A"): a, name.format("B"): b}, path / "adapter_model.safetensors")
        config = {"r": 4, "lora_alpha": 8, "target_modules": "q_proj", "base_model_name_or_path": "base"}
        (path / "adapter_config.json").write_text(json.dumps(config))
        (path / "sft_config.json").write_text("{}")
    out = tmp_path / "out"
    subprocess.run([sys.executable, "scripts/combine_adapters.py", "--out", str(out),
                    *(str(tmp_path / f"a{k}") for k in range(3))], check=True)
    state, config = load_file(out / "adapter_model.safetensors"), json.loads((out / "adapter_config.json").read_text())
    assert config["lora_alpha"] / config["r"] == 2
    assert torch.allclose(state[name.format("B")] @ state[name.format("A")], sum(updates) / 3, atol=1e-5)


def test_length_grouped_batches_keep_every_draw_and_group_similar_lengths():
    from ddcu.train.sft_data import LengthGroupedBatches

    draws = list(range(64))
    lengths = [float((i * 37) % 64) for i in range(64)]
    batches = list(LengthGroupedBatches(draws, lengths, batch_size=8, pool=8))
    assert sorted(i for b in batches for i in b) == draws
    assert all(max(lengths[i] for i in b) - min(lengths[i] for i in b) < 8 for b in batches)
