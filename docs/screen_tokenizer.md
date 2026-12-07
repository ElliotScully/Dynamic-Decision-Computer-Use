# Screen tokenizer (SPEC §3.2 variants 1 and 2)

Code: `src/ddcu/screen_tokenizer/`. Tests: `tests/test_screen_tokenizer.py` (tiny random
Qwen3-VL, CPU). Tested against transformers 5.25.

## How visual tokens flow in Qwen3-VL

1. The processor cuts the screenshot into 16 px patches. It orders them so that each
   group of 4 consecutive rows of `pixel_values` is one 2x2 block. It also expands each
   `<|image_pad|>` into `t*h*w/4` placeholder tokens and marks them with
   `mm_token_type_ids == 1`.
2. The vision tower adds interpolated learned position embeddings and 2D rotary
   positions, then runs full attention over the image. Its merger turns each 2x2 block
   into one LLM-sized token. Three intermediate layers go through their own mergers to
   produce DeepStack features, one per merged token.
3. `Qwen3VLModel.forward` scatters the merged tokens into the placeholder positions. The
   same placeholder mask (`visual_pos_masks`) is used to add DeepStack features to the
   hidden states after the first LLM layers.
4. `get_rope_index` gives each visual token an M-RoPE position (t, h, w), offset by the
   text position where the image starts. The text after the image continues from
   `start + max(h, w)/2`, not from `start + token count`.

## Integration point

Selection happens after the vision tower's merger and before the LLM. No model code is
patched. Qwen3-VL in transformers 5.x already accepts what we need:

- `mm_encoder_outputs={"image": ...}`: precomputed merged tokens and DeepStack
  features, in the format returned by `get_image_features`. `compress_inputs` passes only
  the kept rows of both, so they stay aligned.
- `position_ids` with shape (4, B, L): one text row plus three M-RoPE rows. We compute
  the full-sequence ids with the model's own `get_rope_index`, then gather the columns of
  the kept tokens. Each kept token keeps its original (t, h, w), and text after the image
  keeps the position it had in the full prompt. The text row is `arange` over the
  compressed sequence. It only feeds the causal mask.
- The placeholder run in `input_ids` and `mm_token_type_ids` shrinks to the kept count.
  The model's own placeholder check, `masked_scatter`, and DeepStack injection then work
  unchanged.

`generate` works with the same kwargs. It drops `mm_encoder_outputs` after prefill and
extends every row of `position_ids` by +1 per step, which matches the uncompressed
model's decode positions. With keep ratio 1.0, logits are bit-identical to the unhooked
model and greedy generations match (tested).

## Pruner (variant 1)

`TokenScorer` is a 2-layer MLP. Its input is the LayerNormed visual token plus a
projection of a task embedding. The task embedding is the mean input embedding of the
prompt's text tokens, so it costs no extra forward pass. The output layer starts at
"keep everything" (logit 4).

- **Inference** (`compress_inputs`): hard top-k, with k as a fixed ratio or as
  "probability > threshold" clamped to `[min_tokens, max_ratio*N]`. Kept indices are
  sorted to preserve raster order. `merge=True` averages each dropped token, and its
  DeepStack rows, into its most cosine-similar kept token (ToMe-style).
- **Training** (`soft_inputs`): the sequence stays full length. Each visual token j gets
  a Gumbel-sigmoid keep probability p_j, and log(p_j) is added to every attention logit
  whose key is j. This scales the softmax weight on j by p_j, so p_j = 0 is exactly
  dropping j. A test checks that at temperature 0.001 the text-position logits match the
  hard-drop path to 1e-5.

## S1 distillation

`distill_step` runs the vision tower once. The frozen model on full tokens is the
teacher, and the same frozen model on the soft mask is the student. The loss is
KL(teacher || student) on next-token distributions at the text positions after the last
image. An optional hidden-state MSE at a chosen layer can be added, plus λ times the mean
keep probability. Only the scorer has trainable parameters.

## Temporal delta (variant 2)

`DeltaEncoder` is per-episode state that caches one screen. The cache holds the
`pixel_values` its tokens were computed from, the merged tokens, and every DeepStack
level.

On the next screenshot with the same grid:

1. Changed tokens are those where `max |Δpixel|` over the token's 4 patch rows exceeds
   `threshold`. This is a reshape of `pixel_values`; no image work is needed.
2. The changed tokens, plus a `halo` ring of neighbours for context, are re-encoded as
   one short sequence. Each patch keeps its original rotary position and interpolated
   position embedding. The vision tower accepts these as precomputed kwargs
   (`position_ids`, `interp_indices`, `interp_weights`, `cu_seqlens`).
3. Only the changed tokens' new features are written back. Cached pixels are updated
   only for the re-encoded tokens, so changes below the threshold cannot pile up
   unnoticed.

A grid change or an empty cache triggers a full encode. With a halo that covers the
screen, the result equals a full re-encode (tested).

How it combines with the pruner: `encode` returns features in the `get_image_features`
format plus a `changed` mask. There are two uses:

- **Refresh**: pass the features as `image_outputs` to `compress_inputs`. This saves
  vision compute, and the pruner then picks tokens from the whole screen.
- **Delta tokens**: when the previous screen's tokens are already in the LLM context,
  also pass `candidates=[changed]`. The pruner then picks only among changed tokens.
  They keep their original M-RoPE (h, w) inside the new image's block.

## Open risks

- **Delta-token semantics are untrained.** The backbone has never seen a "partial screen"
  image. Before relying on this, S1 needs a variant where the teacher sees the full
  current screen and the student sees the previous screen plus delta tokens.
- **Delta features are approximate.** Changed tokens are encoded without full-screen
  context, apart from the halo. Scrolling changes nearly every token, so it falls back
  to about a full encode; there is no motion compensation.
- **Train/inference gap.** The soft mask keeps the full sequence, so training saves no
  memory, and it needs a float 4D mask: sdpa or eager, not flash-attention-2. We
  should anneal the temperature toward the hard regime.
- **Weak task signal.** The mean of raw input embeddings includes chat-template and
  system tokens. If selection ignores the task, we can switch to a hidden state from a
  cheap text-only prefix pass.
- **No count gradient with a fixed ratio.** The λ term only shapes counts with the
  threshold policy. With a fixed ratio it only pushes the scores toward ranking.
- **Version fragility.** The integration relies on several transformers 5.x internals:
  - the `mm_encoder_outputs` kwarg and its generate handling;
  - the 4-row `position_ids` convention;
  - the `get_rope_index(input_ids, mm_token_type_ids, ...)` signature;
  - the precomputed-kwarg pop mechanism in `transformers.vision_utils`;
  - custom 4D masks being passed through as-is.

  Pin transformers, and keep the keep-ratio-1.0 test as the guard.
