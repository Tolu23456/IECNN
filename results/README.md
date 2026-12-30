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

## P02 anchor reproduction (G4-open, T4)

- Kernel `voidmaster000/iecnn-g4open-p02-reproduce` (version 2, T4,
  2026-12-30, Python 3.13.16, torch 2.11.0+cu130, CUDA 13.0, cuDNN 92700;
  total kernel **457.94 s**).
- Records: `results/p02_reproduce/` (`p02_reproduce_summary.json`,
  `p02_reproduce_manifest.json`, `p02_reproduce_ubm.json`,
  `p02_iecnn.metrics.json`, `p02_baseline.metrics.json`,
  `p02_reproduce_kernel.log`).
- Protocol: mounted `nightfury1103/enwik8`; 200 KB train-only UBM (vocab 543,
  fingerprint `20486802…`, exact hash in manifest); 10 MB train / 500 KB val
  slices; test never read; batch 32, 5,000 steps, seed 0, lr 0.003, warmup
  100, 256 eval blocks. Configs: `configs/g4open/ref_iecnn.json` and
  `configs/g4open/ref_baseline.json`.

| Run | bpb | params | steps | wall s | per-spot bpb |
|---|---:|---:|---:|---:|---|
| IECNN `z_base_prefix_step` | 3.2123 | 62,834 | 5000 | 363.4 | [3.2347, 3.2324, 3.1135, 3.2704] |
| Matched baseline (`d=38,h=2,L=2,ff=200`) | 2.9718 | 64,316 | 5000 | 64.9 | [2.8699, 3.0167, 2.9034, 3.1022] |

Both anchors reproduced within the 0.03-bpb tolerance with exact parameter
counts and `stop_reason="steps"`; all checks in `p02_reproduce_summary.json`
are true (`passed: true`). IECNN train elapsed 324.08 s; baseline train
elapsed 36.48 s.

## P03 seed noise and full-val comparison (G4-open, T4)

- Kernel `voidmaster000/iecnn-g4open-p03-noise` (version 1, T4, 2026-12-30,
  Python 3.13.16, torch 2.11.0+cu130, CUDA 13.0, cuDNN 92700; total kernel
  **1213.56 s**). Records: `results/p03_noise/` (`p03_noise_summary.json`,
  `p03_noise_manifest.json`, `p03_noise_ubm.json`, per-seed
  `p03_{iecnn,baseline}_s{0,1,2}.{metrics,fullval}.json`,
  `p03_noise_kernel.log`).
- Protocol: same UBM/10 MB train/500 KB val slices, test never read, 5,000
  steps, batch 32, lr 0.003, warmup 100, seeds 0/1/2; 256-block checkpoint
  selection, then best checkpoints scored on the full 500 KB val slice
  (`bpb` over all **94,418** non-overlapping blocks; encoded val tokens
  377,675). All runs completed 5,000 steps with `stop_reason="steps"`.

| Model | Seed | 256-block bpb | Full-val bpb | Full − 256 | Params | Best step | Wall s |
|---|---:|---:|---:|---:|---:|---:|---:|
| IECNN | 0 | 3.2123 | 3.2096 | −0.0027 | 62,834 | 5000 | 325.9 |
| IECNN | 1 | 3.2517 | 3.2197 | −0.0320 | 62,834 | 5000 | 319.8 |
| IECNN | 2 | 3.2198 | 3.2863 | +0.0665 | 62,834 | 3500 | 316.4 |
| Baseline | 0 | 2.9718 | 2.9807 | +0.0090 | 64,316 | 5000 | 61.6 |
| Baseline | 1 | 2.9311 | 3.0060 | +0.0749 | 64,316 | 4500 | 61.6 |
| Baseline | 2 | 3.0605 | 3.0544 | −0.0061 | 64,316 | 5000 | 61.3 |

Mean ± stdev over seeds 0,1,2 (`p03_noise_summary.json`): IECNN 256-block
**3.2280 ± 0.0209**, full-val **3.2385 ± 0.0417**; baseline 256-block
**2.9878 ± 0.0661**, full-val **3.0137 ± 0.0374**. Full-eval wall time:
~12 s per IECNN checkpoint, <1 s per baseline checkpoint.

Decision recorded in `pack/specs/TARGET.md`: all later work uses the fixed
full-val evaluation (**94,418 blocks**, `eval_blocks=94418`, now set in
`configs/g4open/ref_iecnn.json` and `configs/g4open/ref_baseline.json`). The
original **0.08 bpb** threshold (2 × pooled full-val seed sd 0.0396) was
withdrawn on 2026-12-30: comparisons are paired by seed, so the active rule is
the paired-difference rule in `pack/specs/TARGET.md` (P03 baseline−IECNN
paired differences `[-0.228857, -0.213645, -0.231898]`, mean `-0.224800`,
paired sd `0.009779`, 95% t-interval `[-0.249093, -0.200507]`; 1-seed
difference <0.03 is UNCLEAR; final claims need 3 paired seeds with mean, all
three differences, and a 95% t-interval excluding zero; ablation gates remain
>=0.03 on every seed). Number source: the JSON records in
`results/p03_noise/`. P02's historical anchors remain tied to the pre-P03
256-block configs at commit `d146bcf`.

## P04 skill decomposition (G4-open, T4)

- Kernel `voidmaster000/iecnn-g4open-p04-skill` (version 1, T4, 2026-12-30,
  Python 3.13.16, torch 2.11.0+cu130, CUDA 13.0, cuDNN 92700; total kernel
  **1800.37 s**). Records: `results/p04_where_is_skill/`
  (`p04_skill_summary.json`, `p04_skill_manifest.json`, `p04_skill_ubm.json`,
  per-variant `p04_{A_full,B_readout_only,C_dots_only,D_unigram_unary}`
  `.config.json`/`.metrics.json`/`.fullval.json`, and
  `p04_where_is_skill_kernel.log`).
- Protocol: same 200 KB train-only UBM (vocab 543, fingerprint `20486802…`),
  10 MB train / 500 KB val slices, test never read, batch 32, 5,000 steps,
  seed 0, lr 0.003, warmup 100. Every best checkpoint was scored on all
  **94,418** non-overlapping blocks of the 500 KB val slice
  (`eval_batch_size=256`). All runs used the reference `z_base_prefix_step`
  shape and completed 5,000 steps with `stop_reason="steps"`.
- Variants: A full chain with dot beliefs (`unary_source="dots"`); B chain
  readout with uniform unary (`unary_source="uniform"`); C dots-only
  factorized (`joint_mode="factorized"`, 46,226 params); D chain with a
  frozen add-1 smoothed unigram unary from the 10 MB train slice
  (`unary_source="unigram"`, 7,704,816 train tokens, buffer verification
  `frozen_unigram_verified=true`).

| Variant | Full-val bpb | Params | Best step | Wall (s) | Per-spot bpb |
|---|---:|---:|---:|---:|---|
| A full | **3.2096** | 62,834 | 5000 | 444.3 | [3.2157, 3.2127, 3.1919, 3.2182] |
| B readout-only (uniform unary) | **3.1922** | 62,834 | 5000 | 442.5 | [3.2007, 3.1945, 3.1752, 3.1984] |
| C dots-only (factorized) | **4.0515** | 46,226 | 4500 | 382.7 | [3.4519, 4.0946, 4.2774, 4.3814] |
| D unigram unary + chain | **3.1951** | 62,834 | 5000 | 427.2 | [3.2082, 3.2005, 3.1778, 3.1941] |

A reproduces P03 seed-0 full-val 3.2096 exactly. Contributions
(`p04_skill_summary.json`): A−B **+0.0174 bpb**, so gate margin **B−A =
−0.0174 bpb** (uniform unary beats dot beliefs; dots contribute no
measurable positive skill, 0.3174 bpb short of the pre-registered >=0.30
margin; under the corrected 1-seed rule the 0.0174 difference is inside the
<0.03 UNCLEAR band, not the withdrawn 0.08 pooled-sd rule);
C−A **+0.8419 bpb** (removing chain readout costs ~0.84 bpb, so the chain
readout carries the skill); A−D **+0.0145 bpb**; B−D **−0.0030 bpb**. A's
per-round bpb [3.2250, 3.2087, 3.2095, 3.2096] (round 4 equals final bpb;
flat after round 2). A's dot-belief unary bpb is 4.2283 vs C's factorized
product 4.0515 (C's beliefs are 0.1768 lower despite factorized-only
training).

## E01 causal-workspace screen (G4-open, T4)

- Kernel `voidmaster000/iecnn-g4open-e01-causal-screen` (version 2, T4,
  2026-12-30, Python 3.13.16, torch 2.11.0+cu130, CUDA 13.0, cuDNN 92700;
  total kernel **604.64 s**). Records: `results/e01_screen/`
  (`e01_screen_summary.json`, `e01_screen_manifest.json`, `e01_screen_ubm.json`,
  per-variant `e01_screen_*.config.json`/`.metrics.json`/`.fullval.json`,
  `e01_screen_kernel.log`). Version 1 aborted after completing causal_n1,
  causal_n4 and nodots_n1 when the uniform control's `6.862072` bpb differed
  from expected `6.862210` by `1.38e-4` bpb > the `1e-5` check; the aggregate
  tolerance was widened to `1e-3` bpb in commit `cd9d339` (not a per-probability
  check), and version 2 completed all variants. No v1 result is recorded.
- Protocol: same 200 KB train-only UBM (vocab 543, fingerprint `20486802…`),
  10 MB train / 500 KB val slices, test never read, batch 32, seed 0, 1,000
  steps. E01 uses `causal_workspace=true` (K=1, W=15, chain readout OFF,
  factorized settlement); `nodots_*` sets `uniform_dots=true` (beliefs fixed
  uniform, independent of dot parameters/inputs). Every E01 best checkpoint
  was scored on the exact **377,672** target positions (94,418 K=4 baseline
  blocks, 499,996 bytes, `eval_batch_size=256`); baseline anchor scored the
  same positions (94,418 blocks).

| Run (seed 0, 1,000 steps) | Full-val bpb | Params | Rounds bpb | Wall (s) |
|---|---:|---:|---|---:|
| causal_n1 | **3.6622** | 40,610 | [3.6720, 3.6635, 3.6625, 3.6622] | 102.5 |
| causal_n4 | **3.7235** | 64,300 | [3.7658, 3.7419, 3.7318, 3.7235] | 99.3 |
| nodots_n1 (uniform control) | **6.8621** | 40,610 | all 6.8621 | 92.3 |
| nodots_n4 (uniform control) | **6.8621** | 64,300 | all 6.8621 | 97.6 |
| baseline anchor | **3.6237** | 64,316 | per-spot [3.6181, 3.6277, 3.6169, 3.6321] | 45.3 |

Contrasts (`e01_screen_summary.json`): causal_n1 − nodots_n1 = **−3.1998**;
causal_n4 − nodots_n4 = **−3.1386**; causal_n1 − baseline = **+0.0385**
(worse); causal_n4 − baseline = **+0.0998** (worse); n4 − n1 = **+0.0613**
(more dots worse). Under the corrected 1-seed rule all three >0.03
differences are outside the UNCLEAR band: the screen says causal workspace
loses to the matched baseline at 1,000 steps and N=4 is worse than N=1,
while dots clearly beat their uniform controls by >3.1 bpb (so dot+settlement
can use the causal context; uniform controls equal exact uniform CE up to
float32 accumulation). The screen does not satisfy the original "wins beyond
noise" condition; the user-modified E01 plan proceeded to the 5,000-step
full-val stage for the full record (below).

## E01 causal-workspace full stage (G4-open, T4)

- Kernel `voidmaster000/iecnn-g4open-e01-causal-full` (version 1, T4,
  2026-12-30, Python 3.13.16, torch 2.11.0+cu130, CUDA 13.0, cuDNN 92700;
  total kernel **1675.21 s**). Records: `results/e01_full/`
  (`e01_full_summary.json`, `e01_full_manifest.json`, `e01_full_ubm.json`,
  per-variant `e01_full_*.config.json`/`.metrics.json`/`.fullval.json`,
  `e01_full_kernel.log`).
- Protocol: same 200 KB train-only UBM (vocab 543, fingerprint `20486802…`),
  10 MB train / 500 KB val, test never read, batch 32, seed 0, 5,000 steps.
  All runs completed 5,000 steps with `stop_reason="steps"`; params <= 64,316.
  E01 scored exact **377,672** target positions (94,418 K=4 blocks, 499,996
  bytes, `eval_batch_size=256`).

| Run (seed 0, 5,000 steps) | Full-val bpb | Params | Wall (s) | Best step | Notes |
|---|---:|---:|---:|---:|---|
| causal_n1 | **3.3402** | 40,610 | 266.3 | 5000 | rounds [3.3687, 3.3409, 3.3405, 3.3402]; settle 0.9993 |
| causal_n4 | **3.2900** | 64,300 | 268.2 | 5000 | rounds [3.3778, 3.3170, 3.2945, 3.2900]; settle 0.6347 |
| nodots_n1 (uniform control) | **6.8621** | 40,610 | 249.8 | 5000 | all rounds 6.862072 |
| nodots_n4 (uniform control) | **6.8621** | 64,300 | 256.6 | 5000 | all rounds 6.862072 |
| flagoff_ref (previous best) | **3.2096** | 62,834 | 330.8 | 5000 | reproduces P04 A exactly (diff 0.0) |
| baseline anchor | **2.9807** | 64,316 | 119.0 | 5000 | per-spot [2.9751, 2.9912, 2.9739, 2.9828] |

Contrasts (`e01_full_summary.json`): causal_n1 − nodots_n1 = **−3.5219**;
causal_n4 − nodots_n4 = **−3.5720**; causal_n1 − baseline = **+0.3594**
(worse); causal_n4 − baseline = **+0.3093** (worse); n4 − n1 = **−0.0502**
(N=4 better at 5k; single seed); causal_n1 − flag-off best = **+0.1306**;
causal_n4 − flag-off best = **+0.0804**; flagoff_ref − P04 A = **0.0**. Speed:
causal_n4 wall 2.25× baseline (train 240.8 s vs 91.6 s); causal_n1 2.24×.
**Verdict: DROP** for advancing causal workspace — dots clearly use the
causal context (>3.1 bpb better than uniform controls), but both variants
lose badly to the previous best and matched baseline; flag-off reproduces
the previous best exactly. Full report: `pack/reports/E01_causal_workspace.md`.
Next prompt: `pack/prompts/P05_n_sweep.md`.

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
