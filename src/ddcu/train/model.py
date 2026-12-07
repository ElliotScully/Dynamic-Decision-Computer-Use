"""Frozen backbone + processor for S1, either the real model or a tiny random one for CPU."""

from __future__ import annotations

import dataclasses

import torch
from transformers import Qwen3VLConfig, Qwen3VLForConditionalGeneration

from ddcu.model.backbone import Backbone, BackboneConfig, load_processor


def tiny_qwen3vl(seed: int = 0, num_layers: int = 2) -> Qwen3VLForConditionalGeneration:
    """Random Qwen3-VL with the real tokenizer's vocab and special ids, small enough for CPU tests.

    Patch geometry (16 px, 2x2 merge) matches the real processor, so real processor
    outputs feed it directly.
    """
    torch.manual_seed(seed)
    config = Qwen3VLConfig(
        text_config=dict(
            hidden_size=64, intermediate_size=128, num_hidden_layers=num_layers, num_attention_heads=4,
            num_key_value_heads=2, head_dim=16, vocab_size=151936, max_position_embeddings=4096,
            rope_parameters=dict(rope_type="default", rope_theta=10000.0, mrope_section=[4, 2, 2], mrope_interleaved=True),
        ),
        vision_config=dict(
            depth=2, hidden_size=32, intermediate_size=64, num_heads=2, out_hidden_size=64, patch_size=16,
            temporal_patch_size=2, spatial_merge_size=2, num_position_embeddings=2304, deepstack_visual_indexes=[0, 1],
        ),
        image_token_id=151655, video_token_id=151656, vision_start_token_id=151652, vision_end_token_id=151653,
        tie_word_embeddings=True,
    )
    return Qwen3VLForConditionalGeneration(config)


def load_frozen(model_id: str, device: str, tiny: bool = False, max_pixels: int | None = None,
                load_in_4bit: bool = False):
    """(model, processor) with every backbone weight frozen and sdpa attention.

    The soft keep mask is a float 4D attention mask, which flash-attention cannot take.
    `max_pixels` overrides the processor's resize cap (BackboneConfig.max_pixels). `load_in_4bit`
    stores the weights in NF4 (QLoRA), so training fits the shared local 8 GB GPU.
    """
    config = BackboneConfig(model_id=model_id, device=device, load_in_4bit=load_in_4bit)
    if max_pixels is not None:
        config = dataclasses.replace(config, max_pixels=max_pixels)
    if tiny:
        model, processor = tiny_qwen3vl().to(device), load_processor(config)
    else:
        backbone = Backbone(config)
        model, processor = backbone.model, backbone.processor
    model.set_attn_implementation("sdpa")
    model.requires_grad_(False)
    return model.eval(), processor
