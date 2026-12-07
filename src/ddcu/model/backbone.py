"""Load the VLM backbone and turn chat messages into model inputs."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

import torch
from transformers import AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig

# Qwen3-VL turns each 32x32 pixel block into one visual token
# (16 px patches, 2x2 spatial merge).
PIXELS_PER_VISUAL_TOKEN = 32 * 32


@dataclass(frozen=True)
class BackboneConfig:
    model_id: str = "Qwen/Qwen3-VL-2B-Instruct"
    load_in_4bit: bool = False  # bf16 fits the 2B model in 8 GB
    # LLM.int8 base weights (eval only): near bf16 accuracy at ~half the memory, for a GPU without
    # room for bf16 plus headroom. The adapter stays unmerged, as on a 4-bit base.
    load_in_8bit: bool = False
    # A 160x210 MiniWoB screen is upscaled ~2x to reach min_pixels (~130 visual
    # tokens). The processor default (64 tokens min) leaves small UI text at
    # roughly native resolution.
    min_pixels: int = 128 * PIXELS_PER_VISUAL_TOKEN
    max_pixels: int = 1024 * PIXELS_PER_VISUAL_TOKEN
    device: str = "cuda"
    # LoRA adapter dir from S3 (ddcu.train.sft), merged on load; kept unmerged on a 4-bit base, as
    # it was trained there (QLoRA, `train_sft.py --load-in-4bit`).
    adapter_path: str | None = None
    # Divides the decide readout's label logits (S4 temperature scaling, ddcu.gate.calibration).
    decide_temperature: float = 1.0
    # S1 screen tokenizer: a trained TokenScorer checkpoint; when set, every encoded
    # prompt keeps only `keep_ratio` of its visual tokens (ddcu.screen_tokenizer).
    scorer_path: str | None = None
    keep_ratio: float = 0.33


def load_processor(config: BackboneConfig):
    # min/max_pixels too: Qwen2-VL-based configs (e.g. UI-TARS) set them top-level, which
    # would otherwise override `size`.
    return AutoProcessor.from_pretrained(
        config.model_id,
        size={"shortest_edge": config.min_pixels, "longest_edge": config.max_pixels},
        min_pixels=config.min_pixels,
        max_pixels=config.max_pixels,
    )


def encode_messages(processor, messages: list[dict], continue_final_message: bool = False) -> dict:
    """Apply the chat template and process images (CPU tensors, batch of one).

    With continue_final_message the last (assistant) message is left open so
    the next token continues it; otherwise a fresh assistant turn is opened.
    """
    return processor.apply_chat_template(
        messages,
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
        add_generation_prompt=not continue_final_message,
        continue_final_message=continue_final_message,
    )


def limit_local_gpu_memory() -> None:
    """On the shared local RTX 5060 (8 GB) the desktop needs ~1.5 GB free or the display
    drops, so cap this process. Set DDCU_GPU_FRACTION=1 on cloud GPUs (Modal does)."""
    fraction = float(os.environ.get("DDCU_GPU_FRACTION", "0.65"))
    if fraction < 1 and torch.cuda.is_available():
        torch.cuda.set_per_process_memory_fraction(fraction)


class Backbone:
    def __init__(self, config: BackboneConfig = BackboneConfig()):
        if str(config.device).startswith("cuda"):
            limit_local_gpu_memory()
        self.config = config
        self.processor = load_processor(config)
        self.tokenizer = self.processor.tokenizer
        quantization = None
        if config.load_in_4bit:
            quantization = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.bfloat16,
            )
        elif config.load_in_8bit:
            quantization = BitsAndBytesConfig(load_in_8bit=True)
        self.model = AutoModelForImageTextToText.from_pretrained(
            config.model_id,
            dtype=torch.bfloat16,
            device_map=config.device,
            quantization_config=quantization,
        )
        if config.adapter_path:
            from peft import PeftModel

            self.model = PeftModel.from_pretrained(self.model, config.adapter_path)
            if quantization is None:
                self.model = self.model.merge_and_unload()
        self.model.eval()
        self.scorer = None
        if config.scorer_path:
            from ddcu.train.checkpoint import load_scorer

            self.scorer, _ = load_scorer(Path(config.scorer_path), config.device)
            self.scorer.eval()
        self.image_token_id = self.tokenizer.convert_tokens_to_ids(self.processor.image_token)

    def encode(self, messages: list[dict], continue_final_message: bool = False) -> dict:
        """`encode_messages` on the model's device, compressed by the screen tokenizer if
        one is configured. Either way the result can go straight into forward/generate."""
        inputs = encode_messages(self.processor, messages, continue_final_message).to(self.model.device)
        if self.scorer is None:
            return inputs
        from ddcu.screen_tokenizer.integration import compress_inputs
        from ddcu.screen_tokenizer.pruner import KeepPolicy

        with torch.no_grad():
            compressed = compress_inputs(
                self.model, self.scorer,
                input_ids=inputs["input_ids"],
                mm_token_type_ids=inputs["mm_token_type_ids"],
                image_grid_thw=inputs["image_grid_thw"],
                attention_mask=inputs["attention_mask"],
                pixel_values=inputs["pixel_values"],
                policy=KeepPolicy(ratio=self.config.keep_ratio),
            )
        return compressed.model_kwargs()

    def visual_tokens(self, inputs: dict) -> int:
        return int((inputs["input_ids"] == self.image_token_id).sum())
