# Run records

All PyTorch execution is done on Kaggle (no local PyTorch install). Each kernel
bundles the working tree with `scripts/make_kaggle_kernel.py` and downloads its
small JSON records from `/kaggle/working/results`; checkpoints stay on Kaggle.

## Kernel verification

- **Current cleaned stable G4 tree** — `voidmaster000/iecnn-v0-foundation-cpu29`
  (CPU, torch 2.11.0+cpu, 2026-12-23): `pytest -q` reported **61 passed,
  3 warnings** (`results/foundation_cpu29/iecnn-v0-foundation-cpu29.log`).
  Covers pure-Python plus torch forward/backward, retained chain/prefix
  recurrence and scan, focus allocation, coverage masks, ablations,
  STE cost gradient, shared-dot parameter count, tiny-batch overfit, baseline
  causality/padding, IECNN/baseline generation and the train time-cap +
  prompt-samples smoke test. The smoke reference and 30-step copy stage-1
  gate also passed (`STAGE1_DONE`; stage-1 records in the same directory).
  Local pure-Python: `python3 -m pytest -q` → 40 passed, 21 skipped.
- Initial foundation kernel `voidmaster000/iecnn-v0-foundation-cpu` (CPU,
  torch preinstalled) reported 46 passed, 1 warning; later history records
  below are archived evidence. Historical sections may name mechanisms since
  removed from stable G4; the documented current surface is `docs/protocol.md`
  §6 and `AGENTS.md`.

## Unconstrained dot-based hybrid experiment (separate branch)

These records are **unconstrained experiment-branch evidence only** on
`experiments/unconstrained-dot` (worktree cloned from frozen stable G4); they
are never strict-G4 evidence and never modify `main`.

- CPU validation `voidmaster000/iecnn-v0-hybrid-cpu4` (torch 2.11.0+cpu,
  2026-12-23): `pytest -q` **63 passed, 3 warnings** in 11.68 s, plus smoke
  reference and 30-step stage-1 gate (`STAGE1_DONE`); log/records in
  `results/hybrid_cpu4/`. Covers new `chain_attn` causal attention residual
  (normalization, spot-s target causality, gradients, decode/argmax parity)
  and `prefix_attn` low-rank prefix attention (strict-init parity, padding
  invariance, all-masked finiteness, causal/bidirectional direct masks,
  shared-dot parameter sharing, validation, parameter delta).
- GPU diagnostic `voidmaster000/iecnn-v0-hybrid-gpu1` launched (T4, 5,000
  steps, batch 32, seed 0, 256 eval blocks, same enwik8 UBM/slices/fingerprint,
  test never read; 8 hybrid variants + strict reference + matched baseline;
  queued). One snapshot variant `h_e36_H40_2L104_noscan` is 64,363 params
  (+47 over the 64,316 matched budget) and is excluded from matched-budget
  claims; local body initially used ff=100 (actual count 63,779) and asserts
  the budget before runs.
- GPU diagnostic `voidmaster000/iecnn-v0-hybrid-gpu1` completed (T4, 5,000
  steps, batch 32, seed 0, 256 eval blocks, same UBM/slices/fingerprint,
  test never read; `results/hybrid_gpu1/`, total kernel 3,028.1 s). Best
  overall `h_e36_H40_2L104_noscan` **2.9593 bpb** (64,363 params, +47 over
  budget — excluded from matched-budget claims); best within budget
  `h_e36_H36_2L88_scan` **2.9816 bpb** (64,151 params, 0.0098 above the
  matched baseline 2.9718); strict reference reproduced 3.2123. Hybrid train
  elapsed 255–323 s vs baseline 37.6 s (compute not yet matched); seed-0
  diagnostic only, no multi-dot/ablation evidence yet.


- GPU diagnostic `voidmaster000/iecnn-v0-hybrid-gpu2` pushed/queued (kernel id
  154452491; T4, 5,000 steps, batch 32, seed 0, 256 eval blocks, same
  enwik8 UBM/slices/fingerprint, test never read; env `DIAG_TOTAL_SECONDS=5400`,
  `DIAG_VARIANT_SECONDS=450`). 12 matched-budget variants + matched baseline,
  all prevalidated `<= 64,316` params against the corrected analytic count
  formula (verified exact against GPU1). Variants: `m103_base` (64,217),
  `m103_g0`, `m103_nobias` (ff107, 64,227), `m103_pa8` (64,237),
  `m_e36H36_ff116` (64,315), `m_N2_e24H24_perdot` (64,227),
  `m_N2_e36H40_shared` (64,217), `m103_r1` (64,109), `m103_plain`,
  `m103_sum` (61,337 ablation), `m103_claim0`, `m_noattn_H89` (64,208);
  baseline d38/h2/L2/ff200 (64,316). Results pending; pull to
  `results/hybrid_gpu2/`. Unconstrained evidence only.


- GPU diagnostic `voidmaster000/iecnn-v0-hybrid-gpu2` completed (T4, 5,000 steps,
  batch 32, seed 0, 256 eval blocks, same UBM/slices/fingerprint as GPU1, test
  never read; `results/hybrid_gpu2/`, total kernel **3,449.9 s**; all 13 runs
  completed 5,000 steps; manifest train/val hashes match GPU1). Matched-budget
  seed-0 results sorted by bpb: `m103_claim0` **2.9256** (64,217; claim loss 0;
  settle 0.043), `m_e36H36_ff116` **2.9550** (64,315), `m103_sum` 2.9619
  (61,337 ablation), `m103_pa8` 2.9645 (64,237), baseline 2.9718 (64,316),
  `m103_base` 2.9778 (64,217), `m_N2_e36H40_shared` 2.9800, `m103_g0`
  2.9815, `m103_plain` 2.9864, `m103_nobias` 2.9893, `m103_r1` 2.9921,
  `m_N2_e24H24_perdot` 3.0339, `m_noattn_H89` 3.4152. Single seed; paired
  same-init vs base: claim-lost gives -0.0522 bpb (but settle 1.0→0.043 and
  unary 4.288→4.883), plain_average +0.0086, g0 +0.0037, shared-dot N2 +0.0022.
  Hybrid train 245–282 s vs baseline 39.8 s (~6.2–7.1x) → equal-compute not yet
  matched. Unconstrained evidence only; no G4 claim.


- GPU diagnostic `voidmaster000/iecnn-v0-hybrid-gpu3` pushed/queued (T4,
  5,000 steps, batch 32, 256 eval blocks, same enwik8 UBM/slices/fingerprint,
  test never read; env `DIAG_TOTAL_SECONDS=7200`, `DIAG_VARIANT_SECONDS=450`).
  Seeds 1–2 for matched-budget finalists `m103_claim0`, `m_e36H36_ff116`,
  `m103_pa8`, `m103_base`, `m103_sum` plus matched baseline seeds 1–2, with
  model seed + train seed + generation seed all set together (seed 0 values
  come from GPU2); seed-0 paired claim sweep `m103_claim05`/`claim10`/`claim15`
  (claim 0.05/0.10/0.15; claim0/0.25 already in GPU2); two-dot private probe
  `m_N2_e28H24_ff79` (64,223); then dynamic equal-wall-clock baseline
  `baseline_eqclock_s0` trained for the mean hybrid `train_elapsed_sec`
  (~270 s, up to 100,000 steps). Results pending; pull to `results/hybrid_gpu3/`.
  Unconstrained evidence only.


- GPU diagnostic `voidmaster000/iecnn-v0-hybrid-gpu3` completed (T4, 5,000
  steps, batch 32, 256 eval blocks, same UBM/slices/fingerprint, test never
  read; `results/hybrid_gpu3/`, total kernel **4,381.2 s**; manifest hashes
  match GPU1/GPU2; seeds 1–2 set model+train+generation seed). Equal-step
  3-seed means vs matched baseline **2.9878 ± 0.0661** (seeds 2.9718/2.9311/
  3.0605): `m103_claim0` **2.9530 ± 0.0256** (-0.0349, loses seed 1, settle
  0.043–0.115); `m103_sum` 2.9667 ± 0.0214 (61,337); `m103_pa8` 2.9761 ±
  0.0111; `m_e36H36_ff116` 2.9792 ± 0.0222; `m103_base` 2.9968 ± 0.0214
  (+0.0090). Seed-0 claim sweep 0/0.05/0.10/0.15/0.25 = 2.9256/2.9541/2.9470/
  2.9324/2.9778 (claim 0.15 best nonzero, settle 1.000). Two-dot private
  `m_N2_e28H24_ff79` (64,223) = 3.1218; both dots active with symmetric claims
  and complementary spot shares, but no bpb/specialisation proof. **Equal
  compute:** dynamic equal-clock baseline trained 36,608 steps in 251.2 s =
  **2.5135** vs best hybrid 2.9256 in 268.4 s (gap **0.4121**; baseline ~7.3×
  more steps in comparable wall clock). Equal-step edge is small; equal-compute
  fails decisively; unconstrained evidence only, no G4 claim.


- Efficiency audit + validation (iteration 008): `src/iecnn/torch_model.py`
  now skips unused focus-update math when `focus_dim=0` and has an exact
  `_batched_write_mask` fast path for `N=1, writes_per_dot>=K` returning
  `unresolved` (equivalence test added against `reference_model`). Kaggle CPU
  `voidmaster000/iecnn-v0-hybrid-cpu8` completed: **70 passed, 3 warnings**,
  `PYTEST_RC 0`, smoke and 30-step copy gate passed (`results/hybrid_cpu8/`).
- GPU diagnostic `voidmaster000/iecnn-v0-hybrid-gpu4` pushed/running (T4,
  5,000 steps, batch 32, 256 eval blocks, same enwik8 UBM/slices/fingerprint,
  test never read; env `DIAG_TOTAL_SECONDS=4800`, `DIAG_VARIANT_SECONDS=450`):
  seed-0 parity reruns `m103_claim0` (64,217), `m103_base` (64,217),
  `m103_claim15` (64,217) expected to match GPU2/GPU3; claim-0.15 seeds 1–2;
  seed-0 `max_rounds=2` (`m103_claim15_r2`, 64,145) and `max_rounds=1`
  (`m103_claim15_r1`, 64,109) probes; then re-timed equal-wall-clock baseline
  seed 0 using mean GPU4 hybrid `train_elapsed_sec`. Results pending;
  pull to `results/hybrid_gpu4/`. Unconstrained evidence only.


- GPU diagnostic `voidmaster000/iecnn-v0-hybrid-gpu4` completed (T4, 5,000
  steps, batch 32, 256 eval blocks, same UBM/slices/fingerprint, test never
  read; `results/hybrid_gpu4/`, total kernel **1,491.1 s**; manifest hashes
  match GPU1–GPU3). Optimised forward **exactly replicated** seed-0 records:
  `m103_claim0` 2.92559 vs 2.9256, `m103_base` 2.97785 vs 2.9778,
  `m103_claim15` 2.93237 vs 2.9324 (Δ<5e-5), with **1.46–1.58× faster**
  training (full-round 170.2–174.4 s, ~29.1–29.4 steps/s vs prior ~251–268 s
  / ~18–19 steps/s). Claim-0.15 seeds 0/1/2 = `[2.9324, 2.9848, 2.9657]`,
  mean **2.9610 ± 0.0266** vs baseline 2.9878 (paired Δ -0.0268, 2/3 wins),
  keeping settlement 0.994–1.000, unary 4.325–4.362. Round probes seed 0:
  `m103_claim15_r2` (64,145) 2.9329 in 118.7 s, settle 0.000, claims/dot 8.0;
  `m103_claim15_r1` (64,109) 3.0173 in 91.7 s, settle 0.000, claims/dot 4.0.
  **Equal-compute failure persists:** re-timed equal-clock baseline (budget
  152.5 s) 20,814 steps = **2.5902** (136.45 steps/s); seed-0 best
  `m103_claim0` 2.9256 in 170.2 s (+0.3354), claim15 2.9324 (+0.3421),
  base 2.9778 (+0.3876), r2 +0.3427 vs mean-clock baseline, r1 +0.4271.
  Settlement/freezing still unproven (r2 nearly equal bpb with zero settling);
  unconstrained evidence only, G4 not passed.

**2026-12-24 11:41 UTC**: iteration 010 — attention pass-2 exact
  `out_slice` + non-persistent cached `_causal`/`_eye` masks; optional
  `torch.compile` warmup/fallback in `train.py` with compile timing recorded;
  train/baseline `eval_history`; new out_slice/state-dict and settlement
  round-2/round-3 unit tests. CPU10 caught an invalid test threshold (`5.0`
  outside `[0,1]`), fixed to `1.0`; Kaggle CPU
  `voidmaster000/iecnn-v0-hybrid-cpu11` → **72 passed, 3 warnings**,
  `PYTEST_RC 0`, smoke + 30-step gate passed (`results/hybrid_cpu11/`).
  GPU5 v1 errored because push omitted `--dataset nightfury1103/enwik8`
  (log saved as `iecnn-v0-hybrid-gpu5_v1_missing_dataset_error.log`); v2
  rebuilt with dataset mount and launched (`--gpu --dataset
  nightfury1103/enwik8`; T4, 5,000 steps, batch 32, 256 eval blocks, same
  UBM/slices/fingerprint, test never read; `DIAG_TOTAL_SECONDS=3300`,
  `DIAG_VARIANT_SECONDS=420`). Planned runs: eager pass-2 parity
  `m103_claim15`; compile probe `m103_claim15_compile`; `r2 stable1`;
  controlled 3-round `stable1` vs `stable2` seeds 0/1/2; `plain_average`
  merge ablation; 4-round `stable1`; component profile; equal-clock baseline
  seed 0 with eval history. Results pending pull to `results/hybrid_gpu5/`.
  Unconstrained experiment-branch evidence only; G4 not passed; protected
  `main` untouched.

**2026-12-24 12:17 UTC**: iteration 011 — config-gated target-free
  `chain_attn_dot_ctx` (prefix-only spot belief read + support/conflict/
  settled/filled/entropy stats injected into chain-attention query positions;
  zero-init gate/basis, +1+5e params), `--compile-mode` /
  `--compile-fullgraph` for IECNN and baseline, compile-friendly baseline
  tensorized padded-row fallback (bool `_causal` mask reverted after CPU17
  broke baseline causal parity), new dot-context and baseline padding tests,
  `scripts/analyze_hybrid5.py` and `kaggle/compile_smoke_body.py`. Kaggle CPU:
  CPU12 1 failed/71 passed (fixed stats-shape bug), CPU13/15 **73 passed, 3
  warnings**, CPU14/16/18 compile smokes (IECNN dot-context fullgraph compiled
  with exact bpb parity 7.555543; baseline eager fallback with exact bpb
  11.321269), CPU17 2 failed/71 passed (bool causal mask reverted).
  **GPU5 v2 (`results/hybrid_gpu5/`, T4, 5k, 2,110.3 s)** exact pass-2 parity
  2.932365 vs GPU4 2.9324; `torch.compile` exact parity + **3.577x** train-loop
  speedup (108.6 sps, warmup 47.03 s); settlement contribution confirmed
  (`r3sr1` 2.9766 vs `r3sr2` 2.9951, paired delta -0.01848 3/3 seeds;
  `plain_average` +0.04674); `r2sr1` parity 2.93292 at 1.41x speed; profile
  full step 34.653 ms; equal-clock eager baseline (166.63 s / 23,542 steps)
  2.55811 with compiled hybrid at 46.06 s +0.0243 vs baseline@time and full
  round eager +0.3541 -> equal-compute still unpassed.
  **Iteration 012 (12:30 UTC, complete)**: GPU6
  `voidmaster000/iecnn-v0-hybrid-gpu6-dotctx-compile` (`results/hybrid_gpu6/`,
  1,273.5 s) rejected `chain_attn_dot_ctx`: paired ff102 off 2.9693 vs on
  2.9951 (+0.02578 worse, 2/3 seeds). Compiled `r2_ff103` exact parity 2.932914
  at 131.3 sps; `baseline_compile` exact parity 2.971779 at 191.2 sps;
  `reduce-overhead` **255.7 sps** (2.43x default compile; 1.34x faster step
  rate than compiled baseline; warmup 27.43 s; bpb 2.96016). Equal-clock eager
  baseline (120.42 s) 2.59903 still wins (best hybrid wall-time gap +0.22139).
  **Iteration 013 / `pass.md` Session 001:** OC ⇄ KILO shared-file co-design
  for parallel fast-weight/delta-rule dot equations. Unconstrained
  experiment-branch evidence only; G4 not passed; `main` frozen.

## Synthetic gates (G3)

- Kernel: `voidmaster000/iecnn-v0-synthetic-gates-cpu` (CPU, 300 steps, seed 0,
  atomic/byte UBM `max_compounds=0`, tiny IECNN ~43k params, matched baseline
  ~42k params).
- Records: `results/synthetic_gates/gate_{pattern,copy,repair}_s0.json` plus
  per-variant `*.metrics.json`.

| Task | Uniform bpb | Full | R=1 | Plain avg | No cost | No bid | Shared dots | Baseline |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| pattern | 8.033 | 1.582 | 1.651 | 1.586 | 1.584 | 1.592 | 1.582 | 0.121 |
| copy | 8.055 | 2.612 | 2.596 | 2.543 | 2.558 | 2.552 | 2.621 | 0.207 |
| repair | 8.061 | 0.505 | 0.608 | 0.477 | 0.554 | 0.527 | 0.378 | 0.565 |

Gate observations:
- Full IECNN learns all three tasks far below uniform.
- Multi-round refinement improves over `R=1` on pattern and repair (not copy at
  this budget).
- Settling is observed on repair (`settle_rate` 0.422) and pattern (0.219), not
  copy; dots show distinct claim accuracies on all tasks.
- Full beats the matched tiny Transformer on repair; the teacher-forced
  baseline is much stronger on pattern and copy.
- At this short toy budget `plain_average` is slightly better than full, and
  `shared_dots` (diagnostic, ~1/4 params) is competitive: do not claim broad
  synthetic superiority yet.

## enwik8 pilot (G4)

- Kernel: `voidmaster000/iecnn-v0-enwik8-pilot-cpu` (CPU, completed 2026-12-22).
  A T4 GPU version was queued but not needed for the recorded evidence.
- Records: `results/enwik8_pilot/` (`enwik8_pilot_summary.json`,
  `enwik8_manifest.json`, `enwik8_pilot_manifest.json`, per-variant
  `*.metrics.json`, and the two small UBM artifacts).
- Data: mounted public `nightfury1103/enwik8` raw 100,000,000 bytes, official
  90/5/5 split hashes. Test split never read.
- Recorded pilot caps: UBM trained on first 200,000 bytes of train only
  (vocab 543: 252 atoms + 32 compounds, fingerprint `20486802…`); train slice
  1,000,000 bytes; val slice 200,000 bytes; 300 steps, batch 16, 512 eval
  blocks; IECNN 60,904 params vs matched Transformer 60,628 params
  (d=46, heads=2, layers=2, ff=92, same UBM/blocks).

Primary bpb (lower is better):

| Seed | IECNN full | Transformer baseline |
|---:|---:|---:|
| 0 | 4.4811 | 4.3580 |
| 1 | 4.4828 | 4.4003 |
| 2 | 4.4770 | 4.3339 |
| Mean ± stdev | 4.4803 ± 0.0030 | 4.3641 ± 0.0337 |

Seed-0 ablations: full 4.4811; R=1 4.4884; plain averaging 4.4928; no cost
4.4850; no bid loss 4.4892; shared dots 4.4911 (15,226 params); atomic-only UBM
4.9380. All variants had settle rate 0.0 at 300 steps; hard write count 8 per
dot/block.

**Verdict: G4 NOT passed at this pilot budget** (~0.116 bpb worse than the
matched anchor; novel components directionally positive but tiny; UBM compounds
give the largest gain). Do not scale on this evidence. The caps mean this is an
observability/mechanics run, not a full-corpus benchmark.

## Longer enwik8 run + prompted outputs (≤ 1 hour)

- Kernel: `voidmaster000/iecnn-v0-enwik8-long-cpu` (CPU, completed 2026-12-22,
  total wall clock **2630.8 s = 43.9 min** under a 3500 s hard cap).
- Records: `results/enwik8_long/` (`enwik8_long_summary.json`,
  `enwik8_long_{iecnn,baseline}.metrics.json`,
  `enwik8_long_{iecnn,baseline}.samples.json`,
  `enwik8_long_pilot_manifest.json`, UBM artifact, full kernel log).
- Setup: same UBM as pilot; train slice 10 MB, val slice 500 KB (official
  splits only, test never read); **40,000 equal steps** for both models
  (`equal_steps=true`), batch 16, seed 0; matched params 60,904 (IECNN) vs
  60,628 (baseline). Neither run hit the time cap.
- Results: IECNN **4.2628 bpb** (7.23% acc, settle 0.0) vs matched Transformer
  **2.7076 bpb** (30.96% acc); IECNN train 2117 s, baseline train 481 s.
- Prompt completions: 5 wiki-text prompts × temperatures 0.0 and 0.7 × both
  models, generated from the best-val checkpoint (96 new tokens each). Where
  the baseline produces wiki-like pseudo-English (`<title>Albertrope...`), the
  tiny IECNN produces mostly markup noise/repetition. Full samples are in the
  `*.samples.json` records; excerpts are in `docs/results.md`.
- **Verdict: G4 still NOT passed** (gap widened at 40k steps; seed-0 capped
  diagnostic only, no full-corpus/3-seed claim).

## Revision diagnostics (CPU fallback while accelerator owns queue)

- `results/cpu_diag/` — kernel `voidmaster000/iecnn-v0-cpu-diag`
  (CPU fallback of the accelerator diagnostic body; 1,600 steps, batch 32,
  seed 0, 512 eval blocks, 10 MB train / 500 KB val slices, UBM 200 KB).
  Compares full tagged/m=1, order-blind prefix, R=1, plain average, single dot
  and matched Transformer. Verdict: order-aware prefix and multi-round help
  slightly, but IECNN (4.3549) is far behind baseline (3.2221) and settle rate
  is 0.0 with the old exponential quality target.
- `results/cpu_diag2/` — kernel `voidmaster000/iecnn-v0-cpu-diag2`
  (CPU fallback, 1,200 steps, 256 eval blocks, seed 0; includes normalized-skill
  Q and proposal-loss variants). Verdict: settling now fires (0.480 full,
  0.702 proposal), but block bpb remains ~4.42 vs baseline 3.4841; proposal
  brings only a ~0.005 bpb diagnostic gain. G4 still NOT passed.

## Accelerator architecture diagnostics (T4, 5,000 steps)

All use mounted `nightfury1103/enwik8`, 200 KB train-only UBM (fingerprint
`20486802…`, vocab 543), 10 MB train / 500 KB val slices, test never read,
batch 32, seed 0, lr 0.003, warmup 100, 256 eval blocks. Matched baseline
(`d=38,h=2,L=2,ff=200`, 64,316 params) scored **2.9718 bpb** on the same
protocol.

- `results/gpu_diag4/` — 2,000-step GPU prefix-lag diagnostic (`conv5_singlebig`
  4.2406 best; factorized `full` 4.2796; 9 variants incl baseline 3.2093).
- `results/gpu_diag_chain_a/` — 5,000-step causal chain readout (`chain2`
  3.6655 best; 4 IECNN variants; baseline 2.9718).
- `results/gpu_diag_chain_b/` — 5,000-step single-wide-dot chain (`chain3_singlebig_nolag`
  3.4480 best, 6 variants).
- `results/gpu_diag_rec3/` — 5,000-step chain recurrence/prefix conv (`chain_rec_singlebig_nolag`
  3.3724 best, 8 IECNN variants; baseline 2.9718).
- `results/gpu_diag_arch2/` — 5,000-step recurrence/prefix scan/settlement/lr/bias
  (`chain3_sb_bothrec48` 3.3353 best, 8 variants, up to 86k params).
- `results/gpu_diag_train/` — 5,000-step loss/lr probes on `e28,H80,chain3`
  (`t_claim025` 3.4249 best; lr 0.003/claim 0.25 selected; 8 variants).
- `results/gpu_diag_arch3/` — 5,000-step budget-matched shape search with
  unary/per-spot metrics (`a_e36h48_lag1_rec36` **3.3343 bpb**, 61,682 params,
  unary 4.0659, settle 0.999). New best IECNN; gap to matched baseline 0.3625
  bpb -> G4 still NOT passed.
- `results/gpu_diag_arch4/` — 5,000-step focus/context/pair/skip/H88 probes on
  e28,H80 both-recurrence shape (`x_f0_bothrec48_lag3` 3.3306 best, 68,838
  params over budget; best within budget `x_f0_bothrec48_lag0` 3.3339, 61,782).
- `results/gpu_diag_arch5/` — 5,000-step e36,H48 focus0 variants
  (`y_f0_rec48_pref36` **3.2595 bpb**, 62,834 params, unary 4.0848, settle
  1.000). New best IECNN; gap to matched baseline 2.9718 is 0.2877 bpb -> G4
  still NOT passed.
- `results/gpu_diag_arch6/` — 5,000-step prefix/chain readout knobs
  (`z_base_prefix_step` **3.2123 bpb**, 62,834 params, unary 4.2285, settle
  1.000; `chain_prefix_step` alone gave the gain; residual/conv/wide scan/
  unary scaling weaker). Gap to baseline 0.2405 bpb -> G4 still NOT passed.
- `results/gpu_diag_arch7/` — 5,000-step strict-IECNN shape tweaks around
  `z_base_prefix_step` (`w_step_e40_ch48` 3.2157 best, 63,178 params; no
  variant beat 3.2123). Strict-IECNN plateau at ~3.21-3.26 bpb -> G4 still
  NOT passed. Stable G4 was subsequently frozen as pure documented IECNN;
  obsolete non-dot extensions and unconstrained diagnostics were removed from
  `main` and preserved on separate experiment branches.

### Iteration 014 — GPU7 dense prefix aux (complete) and GPU8 DFM (running)
- `results/hybrid_gpu7/` — `voidmaster000/iecnn-v0-hybrid-gpu7-dense-prefix-aux`
  (T4, 5k steps, batch 32, 256 eval blocks, 200 KB train-only UBM/vocab 543/
  fingerprint `20486802c948015c70e06b26ccd97cb8ae3f69b8c6731cf4c0a4d42481f54229`,
  test never read, 852.7 s; `scripts/analyze_hybrid7.py`). Paired 3-seed
  `aux_prefix=0.25` mean **2.9155 ± 0.0273** vs `aux=0` mean **2.9699 ± 0.0322**
  (delta **−0.05435**, 3/3 seeds); seed-0 sweep `0.10` 2.9255, `0.25` 2.9028,
  `0.50` **2.89090** (64,145 params, compiled baseline 2.97178). `settle_rate`
  drops with aux; GPU7 baseline `reduce-overhead` 320.1 sps vs hybrid
  ~250–267 sps, warmup 3.37–34.61 s (GPU6 step-rate win not reproducible).
- `results/hybrid_gpu8/` (pending pull) — `voidmaster000/iecnn-v0-hybrid-gpu8-dfm-aux`:
  delta-rule fast-weight dot memory (DFM) + dense prefix aux matched-parameter
  2×2 over 3 seeds (`ctrl115`, `dfm90`, `ctrl115_aux`, `dfm90_aux`), plus
  `ctrl90`/`dfm90_r4` probes and compiled/equal-wall baselines;
  `scripts/analyze_hybrid8.py`, CPU24 pytest log `results/hybrid_cpu24/`.


### Iteration 015c–016 — Holds on record (2026-12-24)
- `results/hybrid_cpu26/` renders earlier stale-log note; CPU27–30 are the current ETS/C2 pytest trail: CPU27 78p/3f, CPU28 79p/2f, CPU29 80p/1f (all fixture expected-value errors fixed), **CPU30 81 passed, 1 warning, `PYTEST_RC 0`** (`results/hybrid_cpu30/`).
- `results/hybrid_gpu9/` (`voidmaster000/iecnn-v0-hybrid-gpu9-dfm-v2`, T4 5k, batch 32, 256 eval blocks, same UBM/vocab 543/fingerprint, test never read, 1516.96 s):
  - Dense aux replication 3/3 at ff104: `ctrl104_aux` 2.8979 ± 0.0388 vs `ctrl104` 2.9697 ± 0.0120, paired **−0.07179 bpb**, 3/3 full-5k.
  - DFM not promoted: `dfm91` 2.9854 vs `dfm91_l0` 2.9872 (same-parameter lambda delta **−0.00181**, 3/3, below 0.03); `dfm91` vs `ctrl91` (62,393) mean −0.01489 but 1/3; `dfm91_aux` vs `ctrl91_aux` +0.00199. Approx counts `ctrl104` 64,291; `ctrl91` 62,393; `dfm91_l0`/`dfm91` 64,198; baseline 64,316. Equal-wall baseline (90.83 s / 12,901 steps) 2.67125; no robust equal-wall win (hybrid train 18–20 s vs baseline 15.0 s).
- `results/hybrid_gpu10/` (`voidmaster000/iecnn-v0-hybrid-gpu10-ets-c2-v2`, T4 5k target, same protocol, 2687.95 s): **ETS/C2 rejected** (no ≤−0.03 mean; full-5k pairs neutral/worse; ~38–42 sps vs ~267–278 sps C, 6.5× slower; several time-truncated runs: C_aux025_s2 4314 steps, Es/Ev_aux025_s2 632/609, Evlearn_aux025_s2 605, Ev_aux0_s2 621, E0/E0v 4451/4381 steps). `ets_activity` random probe `[0.0, 1.0]` (pre-update histories); settle_rate not restored; no new best.
- `docs/iecnn_architecture.svg` / `docs/iecnn_architecture.png`: IECNN unconstrained-hybrid schematic in the reference infographic style (Prelude, Round 1, workspace state, Round 2 + DFM, Coda + dense aux, LM head).
