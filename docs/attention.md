# Unconstrained attention block LM (post-constraint-removal phase)

After the strict-IECNN diagnostics plateaued (best chain-readout IECNN
**3.2123 bpb** at 5k steps vs matched Transformer anchor **2.9718**; at 20k
steps **3.0753** vs **2.5935**, gap widening), the architecture bans were
removed. This phase explores an unconstrained attention block LM under the
same matched enwik8 block protocol. Strict-IECNN records remain separate in
§1-12 of `docs/results.md`; unconstrained results must never be presented as
strict-IECNN claims.

## 1. Protocol (unchanged, matched)

- Tokenizer/data: UBM trained on the first 200 KB of `train.bin`; diagnostics
  use a 10 MB train slice and 500 KB validation slice; test split never read.
- Block endpoints: known prefix `x_1..x_W` (`W = 12`) and target block
  `y_1..y_K` (`K = 4`).
- Model input: teacher-forced `[x_1..x_W, y_1..y_{K-1}]` (length 15); the last
  `K` logits at positions `W-1..W+K-2` are scored against `y_1..y_K`.
  This is identical to the matched causal Transformer anchor
  (`docs/protocol.md`, `src/iecnn/baseline.py`).
- Parameter budget: variant parameter count `<= 64,316` (matched anchor
  `d=38, h=2, L=2, ff=200` selected against the IECNN reference budget).
- Training recipe for diagnostics: AdamW, lr 0.003, warmup 100, batch 32,
  5,000 steps, seed 0, 256 eval blocks, dropout 0, tied embeddings.

## 2. No-target-leakage mask

Let `i` be a query position and `j` a key position in the 15-token input.
With `p = W = 12` prefix positions:

```
allowed(i, j) = (j <= i)  or  (prefix_bidir and i < p and j < p)
key_ok(b, j)  = valid_mask[b, j]  or  (i == j)
masked_score(i, j) = -inf unless allowed(i, j) and key_ok(b, j)
```

Prefix tokens are fully known, so bidirectional attention among prefix
positions is allowed; prefix queries never attend to target positions
(`i<p` implies `j<p` for `j<=i`). Target positions stay strictly causal.
Padded keys are masked and padded hidden states are zeroed before any causal
depthwise convolution so padding cannot leak into real positions. Each
query retains its own diagonal key, keeping softmax finite for padded query
rows (their outputs are never scored).

## 3. Architecture (`src/iecnn/attn_model.py`)

Config: `AttnLMConfig`; model: `AttnLM`; exact parameter formula:
`attn_param_count(cfg)`.

- Token embedding `E in R^{V x d}`; optional `embed_scale`: `x <- x * sqrt(d)`.
- Position: `learned` embedding `P in R^{L x d}` or `rope` (half-split
  rotation applied to per-head `q,k` with `theta`), or `none`.
- Per layer (`num_layers`), pre-norm residual block:
  - `norm1` (`rmsnorm` or `layernorm`) -> multi-head self-attention
    `qkv(x)` split into `H` heads of width `d_h`; optional RMSNorm on `q,k`
    (`qk_norm`); `softmax(q k^T / sqrt(d_h) + mask)`; output projection.
  - Optional causal depthwise residual conv (`conv_kernel > 1`):
    `x <- x + depthwise_causal_conv(norm_c(x) * token_mask)`.
  - `norm2` -> FFN: GELU MLP (`d -> ff -> d`) or SwiGLU
    (`w2(silu(w1 x) * w3 x)`, widths `d -> ff -> d`).
- Final norm and vocabulary head tied to `E` (`tie_embeddings=True`);
  `bias` toggles all linear biases.
- Optional extras: `layer_tie` reuses one attention block across `num_layers`;
  `bigram_rank > 0` adds a low-rank input-token shortcut
  `logits += (E[x] A) B^T` with `A in R^{d x r}`, `B in R^{V x r}`;
  `output_bias` adds a vocabulary bias `c in R^V`.
- `train.schedule` in `scripts/train_baseline.py`: `constant` (default, matches
  anchor) or `cosine` over post-warmup steps with floor `min_lr_ratio`;
  `train.weight_decay` defaults to 0.01 (AdamW).
- Exact parameter formula: `attn_param_count(cfg)` includes tied/untied head,
  learned positions, per-layer (or tied) blocks, optional conv block,
  bigram shortcut, and output bias.

## 4. Diagnostic variants (T4, 5k steps, budget-matched)

`kaggle/gpu_diag_attn_body.py` auto-selects `dim_feedforward` up to the
64,316-param budget and runs:

- `baseline`: matched causal Transformer anchor (`arch=transformer`).
- `attn_vanilla`: `d=36,h=2,L=2`, LayerNorm, learned pos, GELU.
- `attn_rope`: vanilla + RoPE.
- `attn_rope_rms`: RoPE + RMSNorm.
- `attn_modern`: RoPE + RMSNorm + SwiGLU + QK norm + embed scale.
- `attn_bidir`: modern + bidirectional attention within the 12-token prefix.
- `attn_bidir_conv`: `attn_bidir` + causal depthwise conv kernel 3.
- `attn_bidir_nobias`: `attn_bidir` with linear biases disabled.
- `attn_L3_d32`, `attn_L1_d48`, `attn_d40_L2`: depth/width reallocations.
- `attn_bidir_bigram`: `attn_bidir` + rank-8 bigram shortcut + output bias.
- `attn_bidir_cosine`: `attn_bidir` + cosine LR schedule (`min_lr_ratio=0.1`).

Run1 (`voidmaster000/iecnn-v0-gpu-diag-attn`) failed after baseline due to an
`arch` kwarg bug in the diagnostic's config builder; baseline reproduced
2.9718 bpb (`results/gpu_diag_attn/`).

Run2 (`voidmaster000/iecnn-v0-gpu-diag-attn2`, T4, 5k steps, seed 0)
completed (`results/gpu_diag_attn2/`). **`attn_rope_rms` (RMSNorm + RoPE +
GELU, d=36/h=2/L=2, ff=231, 64,182 params) reached 2.9100 bpb vs the matched
baseline anchor 2.9718 bpb** (-0.0618 bpb). Ablation ladder at fixed
d=36/h=2/L=2: LN+learned 2.9866 -> LN+RoPE 2.9489 -> RMS+RoPE 2.9100.
Budget-compressed SwiGLU/QK-norm/embed-scale/prefix-bidir variants (ff~151)
all scored 2.976-3.032, worse than full-width GELU. Full table in
`docs/results.md` §14.

## 5. Round 3 (`kaggle/gpu_diag_attn3_body.py`)

- Seeds 1 and 2 for baseline and `attn_rope_rms` at 5k steps.
- `attn_rope_rms` at 20k steps (seed 0) on the same slices/UBM.
- Ablations around `attn_rope_rms`: learned pos, cosine LR (`min_lr_ratio`
  0.1), prefix-bidir, SwiGLU, QK-norm, embed-scale, weight decay 0.
- Shapes with RMSNorm+RoPE+GELU: d=40/h=2/L=2, d=32/h=2/L=2,
  d=32/h=4/L=3, d=40/h=4/L=2, d=48/h=4/L=1 (ff auto-filled <=64,316).
- Round 3 completed (`results/gpu_diag_attn3/`): 3-seed 5k rope_rms mean
  2.9281 (sd 0.036) vs baseline mean 2.9878 (sd 0.065), wins all seeds;
  20k rope_rms 2.5252 vs baseline 2.5935; best 5k shape d40/h4/L2 2.8936
  (ff180, 64,280 params). Full table in `docs/results.md` §15.

## 6. Round 4 (`kaggle/gpu_diag_attn4_body.py`)

- Seeds 1/2 for `d40/h4/L2` (5k), `d40/h4/L2` 20k seed 0, baseline seeds
  1/2 at 20k.
- `d40/h4/L2` probes: wd0, lr 0.002, lr 0.004; shapes L3, L1, d48/h4/L2,
  d36/h6/L2, d48/h8/L2 (ff auto-filled <=64,316).
- Round 4 completed (`results/gpu_diag_attn4/`, 13 runs, total kernel 1326.0 s):
  5k 3-seed `d40/h4/L2` mean 2.9320 (sd 0.034) vs baseline 2.9878,
  losing seed 1; `d36/h2/L2` remains slightly better on mean 2.9281 and wins
  all seeds. 20k: `d40/h4` seed0 2.5463 vs baseline seed0 2.5935, but baseline
  seed1 2.5417 and `d36/h2` seed0 2.5252 are better. LR 0.003 best; wd0
  neutral; L3/L1/d48/h4/d48/h8/d36/h6 shapes all worse. Full table in
  `docs/results.md` §16. Pure-attention sweep is saturating; next is returning
  to dot-based IECNN with an unrestricted hybrid.
