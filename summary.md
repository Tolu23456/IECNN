# summary.md   (READ THIS FIRST. Keep under ~150 lines.)
Last updated: 2026-12-23 09:00 UTC   |   Session #: 2 (continuation)

## 1. GOAL
Original goal: build IECNN v0 from scratch and pass G4 — lower enwik8 val bpb than a matched Transformer at equal params/tokens/compute, with 3 seeds + ablations + <1h training + prompted completions (G4 still not passed). The strict architecture bans (no attention, softmax token-mixing, MLP, GRU/LSTM, transformer blocks) applied only to the original IECNN core. **Latest user direction: remove all constraints and work with attention and so on.** Current phase: unconstrained attention block LM under the same matched enwik8 block protocol; strict-IECNN results stay separate. Local host stays pure-Python (no torch install/download); all PyTorch runs are on Kaggle (CPU validation kernels and T4 GPU kernels).

## 2. CURRENT STATE
- Strict-IECNN best remains `z_base_prefix_step` **3.2123 bpb** (arch6, 5k steps, 62,834 params) vs matched baseline 2.9718 -> gap ~0.2405 bpb. At 20k steps IECNN 3.0753 vs baseline 2.5935 -> gap ~0.482; undertraining is not the fix.
- Arch7 (strict-IECNN shape tweaks around arch6 best) completed: best `w_step_e40_ch48` 3.2157 (63,178 params), no gain over 3.2123; strict-IECNN chain/prefix tweaks plateaued ~3.21-3.26 at 5k. Records `results/gpu_diag_arch7/`.
- New unconstrained attention LM implemented: `src/iecnn/attn_model.py` (`AttnLMConfig`, `AttnLM`, exact `attn_param_count`) with RoPE/learned pos, LayerNorm/RMSNorm, GELU/SwiGLU, QK-RMSNorm, embed scaling, bidirectional-within-prefix attention, causal depthwise conv, tied embeddings, causal generation; optional bigram shortcut, output bias, layer tie.
- **Attention diagnostic round2 (`results/gpu_diag_attn2/`, T4, 5k, seed 0, 13 runs): `attn_rope_rms` 2.9100 bpb vs matched baseline 2.9718 (-0.0618 bpb, first model to beat anchor; d36/h2/L2/RMSNorm+RoPE+GELU, ff231, 64,182 params).** Ladder: LN+learned 2.9866 -> LN+RoPE 2.9489 -> RMS+RoPE 2.9100. Budget-compressed SwiGLU/QK-norm/embed-scale/prefix-bidir (ff~151) all 2.976-3.032; shapes d40/L2 2.9719, d48/L1 2.9827, d32/L3 3.0291.
- `scripts/train_baseline.py` supports `model.arch = "transformer"` (default, unchanged) or `"attn_lm"`; reuses training/eval/checkpoint/sampling loops and the exact matched block input `[prefix_W, targets[:K-1]]` scoring last K logits.
- Governance: no target leakage. Causal target positions; prefix queries may attend bidirectionally only within the fully-known prefix (never targets); padding keys masked; padded states zeroed before causal conv. Training targets only enter loss; test split never read.
- Local pure-Python tests: `python3 -m pytest -q` -> **40 passed, 35 skipped**; compile clean.
- Latest Kaggle CPU torch validation: `foundation_cpu28` -> **75 passed, 3 warnings** (`results/foundation_cpu28/`) including 7 `tests/test_attn_model.py` tests (param formula incl. bigram/output_bias/layer_tie, validation, forward/backward, future-target leakage, padding+conv, generation, end-to-end `arch=attn_lm` + cosine schedule). `foundation_cpu26` had caught a padding/conv leakage bug and test shape bug (fixed).
- Attention run1 `iecnn-v0-gpu-diag-attn` failed after baseline (`arch` leaked into `AttnLMConfig`; baseline reproduced 2.9718). Fixed in `kaggle/gpu_diag_attn_body.py`; round2 `iecnn-v0-gpu-diag-attn2` completed and pulled to `results/gpu_diag_attn2/` (see above).
- **Round3 (`results/gpu_diag_attn3/`, T4, 17 runs, 1459.2s) completed:** 3-seed 5k rope_rms [2.9100,2.9043,2.9700] mean **2.9281** (sd 0.036) vs baseline [2.9718,2.9311,3.0605] mean **2.9878** (sd 0.065); wins all 3 seeds (mean -0.060 bpb). rope_rms 20k **2.5252** (best at 20000, still improving) vs baseline 20k 2.5935 (-0.068). Best 5k shape **d40/h4/L2 (ff180, 64,280 params) 2.8936**; d32/h4/L3 2.9232; d48/h4/L1 2.9517; d40/h2 2.9612; d32/h2 2.9634. Ablations: learned pos 2.9847, wd0 2.8945, cosine 2.9345, prefix-bidir 2.9347, qknorm 2.9429, swiglu 2.9573, embedscale 3.0583.
- **Round4 (`results/gpu_diag_attn4/`, T4, 13 runs, 1326.0 s) completed:** 5k `d40/h4/L2` seeds [2.8936,2.9447,2.9578] mean **2.9320** (sd 0.034) vs baseline mean 2.9878; loses seed1, while `d36/h2/L2` remains better on mean 2.9281 and wins all seeds. 20k baseline seeds [2.5935,2.5417,2.6834] mean 2.6062; `d40/h4` 20k seed0 **2.5463** (beats baseline seed0 2.5935 but worse than baseline seed1 2.5417 and `d36/h2` 20k 2.5252). lr 0.003/wd 0.01 best; wd0 neutral; all other shapes worse. Pure-attention sweep saturating; next = unrestricted dot-based IECNN hybrid (keep dots/writes/chains/prefix-spot equations, relax bans, selectively import attention/RMSNorm/RoPE).
- Docs updated: `docs/attention.md` (new: protocol/mask/architecture/param formula/variants), `docs/architecture.md` constraint-removal note, `docs/results.md` §13 arch7, `results/README.md`, `.context/decisions.md`.
- Working tree dirty/uncommitted on `main`; no commits made.

## 3. KEY FACTS
- Matched protocol: enwik8 public dataset `nightfury1103/enwik8`, UBM trained on first 200 KB train only (vocab 543, fingerprint `20486802c948015c70e06b26ccd97cb8ae3f69b8c6731cf4c0a4d42481f54229`), 10 MB train / 500 KB val slices, test never read; prefix W=12, block K=4; baseline anchor `d=38,h=2,L=2,ff=200` = 64,316 params; AdamW lr 0.003 warmup 100 batch 32 (diagnostics) / eval_blocks 256.
- Baseline: **2.9718 bpb** at 5k steps (acc 0.261), **2.5935 bpb** at 20k (best step 19000, acc 0.3506, per-spot bpb [2.5401,2.6227,2.5184,2.6968]).
- Strict-IECNN best `z_base_prefix_step`: e36,H48,N=1,m=4,focus_dim=0,chain_lags=1,chain_recurrent=True,chain_hidden=48,prefix_recurrent=True,prefix_scan_hidden=36,chain_prefix_step=True,claim=0.25; 62,834 params.
- Arch6/arch7 evidence: `chain_prefix_step` gave -0.0472 bpb (3.2595 -> 3.2123); arch7 local tweaks (prefix_lags, context rank8, recurrence width, lags2, pair4x8/8x8, e40) all 3.2157-3.2630, no improvement.
- Longer20k evidence: `y_f0_rec48_pref36` 3.0753 vs baseline 2.5935; gap widened 0.288 -> 0.482 bpb; per-spot gaps ~0.4-0.55 including spot 0 prefix-only (3.0796 vs 2.5401).
- Attention diagnostic variants (all attn_lm except baseline; auto ff to fit <=64,316): `attn_vanilla` (d36,h2,L2,layernorm,learned pos,gelu,ff~226), `attn_rope` (ff~230), `attn_rope_rms` (ff~231), `attn_modern` (rmsnorm+rope+swiglu+qknorm+embed_scale, ff~153), `attn_bidir` (modern+prefix_bidir), `attn_bidir_conv` (conv_kernel=3), `attn_bidir_nobias`, `attn_L3_d32` (d32,h4,L3,ff~115), `attn_L1_d48` (d48,h4,L1,ff~196), `attn_d40_L2` (d40,h4,L2,ff~119).
- AttnLM param formula validated against `count_parameters` in tests. `prefix_bidir` mask: `j<=i or (i<W and j<W)`; conv input masked by token_mask.
- Kaggle CPU kernel flow: `scripts/make_kaggle_kernel.py OWNER/SLUG --body kaggle/<body>.py --title "..." --out-root /tmp/iecnn_kaggle_kernels`; GPU: add `--dataset nightfury1103/enwik8 --gpu`. Slug must match title-derived slug. Push via Python `KaggleApi().kernels_push(folder)` with backoff; pull `kaggle kernels output OWNER/SLUG -p DIR -o`. Kaggle status objects need attributes (`st.status`); dict-style printed JSON from CLI earlier.
- GPU quota at 08:43 UTC: 22.02h used / 7.98h remaining (refresh 2026-12-26). TPU 0 used / 20h remaining.

## 4. COMPLETED EVIDENCE HIGHLIGHTS
- Synthetic gates (tiny CPU): G3 partial; full learns 3 tasks, multi-round helps pattern/repair, settling/dot specialization observed, beats baseline on repair only.
- enwik8 pilot (300 steps CPU, 3 seeds): IECNN 4.4803 vs baseline 4.3641 -> G4 not passed.
- enwik8 long (40k CPU, seed 0, 43.9 min): IECNN 4.2628 vs baseline 2.7076; prompted completions saved; gap widened.
- Prefix-only Transformer probe: prefix-conditioned independent spots ~4.36 vs teacher-forced AR ~3.53 -> within-block conditioning matters.
- GPU chain series: factorized ~4.1-4.3 -> chain 3.45 -> chain recurrence 3.37 -> arch2 both rec 3.3353 -> arch3 3.3343 -> arch5 3.2595 -> arch6 3.2123 -> arch7 3.2157 plateau. Loss/lr diag chose claim=0.25, lr 0.003.
- Longer20k and arch6/arch7 records under `results/gpu_diag_longer20k/`, `results/gpu_diag_arch6/`, `results/gpu_diag_arch7/`.

## 5. NEXT MOVES
1. Design and implement unrestricted dot-based IECNN hybrid: keep dots/writes/chains/prefix-spot equations, relax strict bans, selectively add attention (causal block/prefix), RMSNorm/RoPE, wider FFN; compare against strict IECNN 3.2123 and pure-attention ceiling 2.8936/2.9281 (3-seed) on the same protocol.
2. Compare attention variants vs baseline 2.9718 (and parity of `attn_vanilla` vs baseline implementation). Identify best modern components; iterate architecture variants (e.g., combos, depth/width, conv/bidir/bias) if gains are promising.
3. If an attention model beats baseline at 5k, test 20k/longer and 3 seeds/ablations; then run full <1h enwik8 GPU training (`kaggle/enwik8_gpu_long_body.py` or new attention version) with prompted completions to satisfy G4; record honestly that this is unconstrained, not strict-IECNN.
4. Sync docs/results/README/decisions/summary after every diagnostic; keep docs/attention.md equations synced with code.
5. If attention variants do not beat baseline, diagnose (parameter allocation, training recipe/schedule, context, dropout/noise, LR/cosine, AdamW betas, weight averaging) before more architecture changes.

## 6. POINTERS
- `docs/attention.md` (new unconstrained attention architecture/protocol), `docs/results.md` §10-13, `docs/{architecture,learning,protocol,milestones}.md`, `results/README.md`.
- `src/iecnn/attn_model.py`, `src/iecnn/baseline.py`, `src/iecnn/torch_model.py`, `src/iecnn/losses.py`, `src/iecnn/train.py`.
- `scripts/train_baseline.py` (arch transformer|attn_lm), `scripts/make_kaggle_kernel.py`.
- `kaggle/gpu_diag_attn_body.py` (attention diagnostic), `kaggle/gpu_diagnostic_body.py` (strict IECNN).
- `docs/attention.md` (unconstrained protocol/mask/architecture/variants).
- `tests/test_attn_model.py`, `tests/test_torch_model.py`.
- Results: `results/gpu_diag_attn4/`, `results/gpu_diag_attn3/`, `results/gpu_diag_attn2/`, `results/gpu_diag_attn/` (run1 baseline only), `results/gpu_diag_arch7/`, `results/gpu_diag_longer20k/`, `results/gpu_diag_arch6/`, `results/foundation_cpu28/`.
