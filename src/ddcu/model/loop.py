"""ECHO looped workspace on top of the decide readout (docs/research/opus.md §1.2-1.3, pilot §3).

The decide prompt is read once by the plain model forward. `capture_context` keeps every
decoder layer's input through forward pre-hooks. Each layer's context keys and values are
rebuilt from those inputs when the workspace needs them, so the prompt never runs again.

The workspace has `think` learned slots T, `evidence` learned slots E, and R, the prompt's last
token (the ":" of "Answer:"). R's next-token logits over the choice labels are the readout. All
workspace tokens sit at R's position. The decoder layers split into:
- prelude [0, start): runs once over the workspace;
- block [start, start + layers): runs K times over the workspace. Before each run the new
  input is injected as in Huginn: x <- x + A·[rms(x); rms(e_k)]. A is linear, low rank and
  zero-initialised;
- coda [start + layers, n): runs on R alone after every iteration. The final norm and the LM
  head then give the label logits z_k.

e_k is zero except on the E slots. Slot j carries the mean layer-`evidence_layer` output over
the token spans (`ddcu.model.spans`) of the j-th best choice under z_{k-1}: its choice line and
its element line. e_1 is zero.

In every layer a workspace token attends to the context and to itself through the model's own
attention. It attends to the other workspace tokens through a second softmax, scaled by a
per-layer, per-head gate that starts at zero, as in LLaMA-Adapter. With K = 1, A = 0 and zero
gates, R's computation is therefore exactly the plain decide readout.
"""

from __future__ import annotations

import dataclasses
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as F
from peft import PeftModel
from torch import nn
from torch.utils.checkpoint import checkpoint
from transformers.models.qwen3_vl.modeling_qwen3_vl import rotate_half

INJECT_RANK = 64  # rank of the input injection A


@dataclass(frozen=True)
class LoopConfig:
    start: int = 12  # first looped decoder layer
    layers: int = 6  # looped block length
    think: int = 4
    evidence: int = 2
    evidence_layer: int = 11  # point evidence pools this layer's output

    @property
    def block(self) -> range:
        return range(self.start, self.start + self.layers)


def _base(model):
    return model.get_base_model() if isinstance(model, PeftModel) else model


def decoder_layers(model) -> nn.ModuleList:
    return _base(model).model.language_model.layers


@dataclass
class Context:
    """What one plain forward leaves for the workspace (all rows of the batch)."""

    hidden: list[torch.Tensor | None]  # hidden[i]: (B, L, D) input of decoder layer i; hidden[n]: last output
    cos: torch.Tensor | None = None  # (B, L, head_dim) rotary tables of every position
    sin: torch.Tensor | None = None


@contextmanager
def capture_context(model):
    """Fill a `Context` during the model forwards run inside the block."""
    layers = decoder_layers(model)
    ctx = Context([None] * (len(layers) + 1))

    def keep_input(i):
        def hook(module, args, kwargs):
            ctx.hidden[i] = args[0]
            if i == 0:
                ctx.cos, ctx.sin = kwargs["position_embeddings"]
        return hook

    def keep_output(module, args, kwargs, output):
        ctx.hidden[-1] = output

    handles = [layer.register_forward_pre_hook(keep_input(i), with_kwargs=True) for i, layer in enumerate(layers)]
    handles.append(layers[-1].register_forward_hook(keep_output, with_kwargs=True))
    try:
        yield ctx
    finally:
        for handle in handles:
            handle.remove()


class LoopWorkspace(nn.Module):
    """The loop's new parameters: workspace slots, injection A and attention gates (float32)."""

    def __init__(self, config: LoopConfig, hidden_size: int, num_layers: int, num_heads: int, slot_std: float):
        super().__init__()
        self.config = config
        self.slots = nn.Parameter(torch.randn(config.think + config.evidence, hidden_size) * slot_std)
        self.inject_down = nn.Parameter(torch.randn(INJECT_RANK, 2 * hidden_size) / (2 * hidden_size) ** 0.5)
        self.inject_up = nn.Parameter(torch.zeros(hidden_size, INJECT_RANK))
        self.gates = nn.Parameter(torch.zeros(num_layers, num_heads))

    @classmethod
    def for_model(cls, model, config: LoopConfig) -> LoopWorkspace:
        base = _base(model)
        text = base.config.text_config
        embed = base.get_input_embeddings().weight
        workspace = cls(config, text.hidden_size, text.num_hidden_layers, text.num_attention_heads,
                        float(embed.detach()[::16].float().std()))  # a row sample: no full fp32 copy
        return workspace.to(embed.device)

    def inject(self, x: torch.Tensor, evidence: torch.Tensor) -> torch.Tensor:
        """x + A·[rms(x); rms(e)]."""
        rms = lambda t: t.float() * torch.rsqrt(t.float().pow(2).mean(-1, keepdim=True) + 1e-6)  # noqa: E731
        update = torch.cat([rms(x), rms(evidence)], -1) @ self.inject_down.T @ self.inject_up.T
        return x + update.to(x.dtype)

    def save(self, path: Path) -> None:
        torch.save({"config": dataclasses.asdict(self.config), "state_dict": self.state_dict()}, path)

    @staticmethod
    def default_path(model_id: str, adapter: Path | None = None) -> Path:
        """loop.pt next to the adapter, else in the (merged) model dir (scripts/merge_adapter.py copies it)."""
        return Path(adapter or model_id) / "loop.pt"

    @classmethod
    def load(cls, path: Path, model) -> LoopWorkspace:
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        workspace = cls.for_model(model, LoopConfig(**checkpoint["config"]))
        workspace.load_state_dict(checkpoint["state_dict"])
        return workspace


# --- one decoder layer over the workspace ------------------------------------

def _rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """x (B, H, T, hd); cos/sin (B, T, hd) or (B, 1, hd)."""
    return x * cos.unsqueeze(1) + rotate_half(x) * sin.unsqueeze(1)


def _heads(proj, x: torch.Tensor, head_dim: int, norm=None) -> torch.Tensor:
    """(B, T, D) -> (B, heads, T, head_dim), with the per-head norm before the transpose as in HF."""
    out = proj(x).view(*x.shape[:-1], -1, head_dim)
    return (norm(out) if norm is not None else out).transpose(1, 2)


def context_kv(layer, hidden: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """The keys and values `layer` computed for the context from its input `hidden` (B, N, D)."""
    attn = layer.self_attn
    h = layer.input_layernorm(hidden)
    keys = _heads(attn.k_proj, h, attn.head_dim, attn.k_norm)
    return _rope(keys, cos, sin), _heads(attn.v_proj, h, attn.head_dim)


def workspace_layer(layer, x, kv, ctx_mask, cos, sin, gate) -> torch.Tensor:
    """`layer` applied to the workspace x (B, W, D) at one position (cos/sin (B, 1, hd)).

    Attention: softmax over the context (`kv`, padding masked by `ctx_mask` (B, N)) and the
    token itself, plus `gate` (heads,) times a softmax over the other workspace tokens.
    """
    attn = layer.self_attn
    batch, width, _ = x.shape
    h = layer.input_layernorm(x)
    q = _rope(_heads(attn.q_proj, h, attn.head_dim, attn.q_norm), cos, sin)
    k = _rope(_heads(attn.k_proj, h, attn.head_dim, attn.k_norm), cos, sin)
    v = _heads(attn.v_proj, h, attn.head_dim)
    ctx_k, ctx_v = kv
    eye = torch.eye(width, dtype=torch.bool, device=x.device)
    own = torch.cat([ctx_mask[:, None, None, :].expand(-1, 1, width, -1), eye.expand(batch, 1, -1, -1)], -1)
    out = F.scaled_dot_product_attention(q, torch.cat([ctx_k, k], 2), torch.cat([ctx_v, v], 2),
                                         attn_mask=own, enable_gqa=True)
    if width > 1:
        others = F.scaled_dot_product_attention(q, k, v, attn_mask=~eye, enable_gqa=True)
        out = out + gate.to(out.dtype)[None, :, None, None] * others
    x = x + attn.o_proj(out.transpose(1, 2).reshape(batch, width, -1))
    return x + layer.mlp(layer.post_attention_layernorm(x))


# --- the loop ----------------------------------------------------------------

def point_evidence(source: torch.Tensor, logits: list[torch.Tensor], spans: list, workspace: LoopWorkspace,
                   width: int) -> torch.Tensor:
    """(B, W, D) evidence: on E slot j, the mean of `source` (B, L, D) over the j-th best choice's spans."""
    config = workspace.config
    length = source.shape[1]
    evidence = source.new_zeros(source.shape[0], width, source.shape[2])
    for b, z in enumerate(logits):
        for j, choice in enumerate(z.topk(min(config.evidence, len(z))).indices.tolist()):
            positions = torch.cat([torch.arange(length + s, length + e) for s, e in spans[b][choice]])
            evidence[b, config.think + j] = source[b, positions.to(source.device)].mean(0)
    return evidence


def run_loop(model, workspace: LoopWorkspace, ctx: Context, attention_mask: torch.Tensor, rows: list[int],
             r: int, label_ids: list[torch.Tensor], spans: list, iterations: int, stop=None,
             kv_cache: dict | None = None) -> list[list[torch.Tensor]]:
    """Label logits after each iteration, `out[k][j]` (C_j,) float32 for batch row `rows[j]`.

    `r` is R's index (the same in every row: batches are left-padded); the context is
    everything before it. `spans[j]` holds row j's choice spans, counted from the sequence
    end. `stop(out)` may end the loop early, after any iteration. `kv_cache` (layer -> context
    keys and values) lets several loops over the same context share them.
    """
    config = workspace.config
    layers = decoder_layers(model)
    base = _base(model)
    cos, sin = ctx.cos[rows], ctx.sin[rows]
    ctx_mask = attention_mask[rows, :r].bool()
    r_cos, r_sin = cos[:, r:r + 1], sin[:, r:r + 1]
    kv_cache = {} if kv_cache is None else kv_cache

    def run(i: int, x: torch.Tensor) -> torch.Tensor:
        if i not in kv_cache:
            # In training, recompute the context keys and values in backward rather than keep
            # every layer's normed context and LoRA activations (~0.5 GB more on a long prompt).
            kv_args = (layers[i], ctx.hidden[i][rows, :r], cos[:, :r], sin[:, :r])
            kv_cache[i] = (checkpoint(context_kv, *kv_args, use_reentrant=False) if torch.is_grad_enabled()
                           else context_kv(*kv_args))
        return workspace_layer(layers[i], x, kv_cache[i], ctx_mask, r_cos, r_sin, workspace.gates[i])

    r_embed = ctx.hidden[0][rows, r:r + 1]
    x = torch.cat([workspace.slots.to(r_embed.dtype).expand(len(rows), -1, -1), r_embed], 1)
    for i in range(config.start):
        x = run(i, x)
    evidence = torch.zeros_like(x)
    source = ctx.hidden[config.evidence_layer + 1][rows]
    out = []
    for k in range(iterations):
        x = workspace.inject(x, evidence)
        for i in config.block:
            x = run(i, x)
        readout = x[:, -1:]
        for i in range(config.block.stop, len(layers)):
            readout = run(i, readout)
        logits = base.lm_head(base.model.language_model.norm(readout[:, 0])).float()
        out.append([logits[j, ids] for j, ids in enumerate(label_ids)])
        if k + 1 == iterations or (stop is not None and stop(out)):
            break
        evidence = point_evidence(source, out[-1], spans, workspace, x.shape[1])
    return out


def stable(history: list[list[torch.Tensor]], temperature: float = 1.0, margin: float = 0.5) -> bool:
    """Stability halting (batch of one): the argmax is the same as at the previous iteration and
    the top-2 gap of the softmax exceeds `margin`."""
    if len(history) < 2:
        return False
    previous, current = history[-2][0], history[-1][0]
    top = (current / temperature).softmax(-1).topk(min(2, len(current))).values
    gap = float(top[0] - (top[1] if len(top) > 1 else 0.0))
    return int(previous.argmax()) == int(current.argmax()) and gap > margin
