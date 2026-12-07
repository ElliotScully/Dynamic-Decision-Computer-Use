"""S1 self-distillation: the model on soft-pruned visual tokens matches itself on full tokens.

loss = KL(teacher || student) on next-token distributions at `target_mask` positions
     + hidden_weight * MSE of hidden states at `hidden_layer` (same positions, optional)
     + token_weight * expected kept fraction (mean keep probability)

Teacher and student share the same frozen backbone; only the scorer is trained. Because the
soft path keeps sequence length unchanged, positions align one-to-one.
"""

from dataclasses import dataclass

import torch
import torch.nn.functional as F

from .integration import soft_inputs
from .pruner import TokenScorer


@dataclass
class DistillConfig:
    token_weight: float = 0.1  # lambda on the kept-token fraction
    hidden_weight: float = 0.0
    hidden_layer: int = -1  # index into outputs.hidden_states
    temperature: float = 1.0  # Gumbel-sigmoid temperature
    noise: bool = True  # Gumbel noise on the keep logits (off: deterministic sigmoid)
    kl_temperature: float = 1.0


def distill_loss(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    keep_probs: torch.Tensor,
    config: DistillConfig,
    student_hidden: torch.Tensor | None = None,
    teacher_hidden: torch.Tensor | None = None,
) -> tuple[torch.Tensor, dict]:
    """Logits (N, V) and hidden states (N, D) are already restricted to the target positions."""
    t = config.kl_temperature
    student = F.log_softmax(student_logits.float() / t, dim=-1)
    teacher = F.log_softmax(teacher_logits.float() / t, dim=-1)
    kl = F.kl_div(student, teacher, log_target=True, reduction="batchmean") * t * t
    kept = keep_probs.mean()
    loss = kl + config.token_weight * kept
    stats = {"kl": kl.item(), "kept_fraction": kept.item()}
    if config.hidden_weight > 0:
        mse = F.mse_loss(student_hidden.float(), teacher_hidden.float())
        loss = loss + config.hidden_weight * mse
        stats["hidden_mse"] = mse.item()
    stats["loss"] = loss.item()
    return loss, stats


def default_target_mask(mm_token_type_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    """Text positions after each sample's last visual token: where the image must be "read"."""
    is_visual = mm_token_type_ids != 0
    positions = torch.arange(is_visual.shape[1], device=is_visual.device)
    last_visual = torch.where(is_visual, positions, -1).amax(1, keepdim=True)
    return (positions > last_visual) & attention_mask.bool()


def distill_forward(
    model,
    scorer: TokenScorer,
    batch: dict,
    config: DistillConfig = DistillConfig(),
    target_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, dict]:
    """Distillation loss for one batch (not yet backpropagated). The backbone must be frozen.

    `batch` holds processor outputs: input_ids, attention_mask, pixel_values, image_grid_thw,
    mm_token_type_ids. The vision tower runs once; teacher and student share its output.
    The LM head only runs at the target positions, which keeps full-vocab logits small.
    """
    want_hidden = config.hidden_weight > 0
    attention_mask = batch.get("attention_mask")
    if attention_mask is None:
        attention_mask = torch.ones_like(batch["input_ids"])
    if target_mask is None:
        target_mask = default_target_mask(batch["mm_token_type_ids"], attention_mask)

    with torch.no_grad():
        image_outputs = model.model.get_image_features(batch["pixel_values"], batch["image_grid_thw"], return_dict=True)
        teacher = model.model(
            input_ids=batch["input_ids"],
            attention_mask=attention_mask,
            image_grid_thw=batch["image_grid_thw"],
            mm_token_type_ids=batch["mm_token_type_ids"],
            mm_encoder_outputs={"image": image_outputs},
            output_hidden_states=want_hidden,
            use_cache=False,
        )
        teacher_logits = model.lm_head(teacher.last_hidden_state[target_mask])

    student_kwargs, keep_probs = soft_inputs(
        model,
        scorer,
        input_ids=batch["input_ids"],
        mm_token_type_ids=batch["mm_token_type_ids"],
        image_grid_thw=batch["image_grid_thw"],
        attention_mask=attention_mask,
        image_outputs=image_outputs,
        temperature=config.temperature,
        noise=config.noise,
    )
    student = model.model(**student_kwargs, output_hidden_states=want_hidden, use_cache=False)
    student_logits = model.lm_head(student.last_hidden_state[target_mask])

    return distill_loss(
        student_logits,
        teacher_logits,
        keep_probs,
        config,
        student_hidden=student.hidden_states[config.hidden_layer][target_mask] if want_hidden else None,
        teacher_hidden=teacher.hidden_states[config.hidden_layer][target_mask] if want_hidden else None,
    )


def distill_step(
    model,
    scorer: TokenScorer,
    optimizer: torch.optim.Optimizer,
    batch: dict,
    config: DistillConfig = DistillConfig(),
    target_mask: torch.Tensor | None = None,
) -> dict:
    """One optimizer step on the scorer (see `distill_forward`)."""
    loss, stats = distill_forward(model, scorer, batch, config, target_mask)
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()
    return stats
