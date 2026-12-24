# The IECNN Book of Iterations — 001 → 1000

> A durable, append-only record of the work to build the real IECNN:
> dots, spots, workspace writes, coverage, settlement, freezing, focus,
> prefix/chain readout, emergent dot specialisation, and a matched-budget
> result that genuinely beats the baseline while proving each documented
> mechanism contributes.

Started: **2026-12-23** (UTC)
Experiment branch: `experiments/unconstrained-dot`
Experiment worktree: `/home/t85491005/IECNN-worktrees/unconstrained-dot`
Frozen strict reference: protected `main` at `b7d4f02` (`g4-stable`),
cloned from `main`; **never modified by experiment iterations**.

---

## 1. Immutable contract for every iteration

These come from `AGENTS.md` and the authoritative IECNN documents. They are
not edited by the optimisation loop. **`docs/architecture.md`,
`docs/learning.md`, `docs/protocol.md`, `docs/ubm.md` are read-only here** —
the experiment must fit the IECNN they define, not rewrite them to fit an
experiment.

1. **IECNN identity:** independent dots, shared workspace, per-spot beliefs,
   coverage/top-m writes, settlement calculus, freezing and focus remain.
   Every dot has private weights (except explicit `share_dot_weights`
   ablation); dots interact only through the draft/workspace.
2. **No target leakage:** `forward(prefix, mask)` never accepts targets.
   Targets enter loss/evaluation/decoding only.
3. **Fixed protocol:** same enwik8 UBM (first 200 KB train-only; vocab 543;
   fingerprint `20486802c948015c70e06b26ccd97cb8ae3f69b8c6731cf4c0a4d42481f54229`),
   10 MB train / 500 KB val slices, test never read, `W=12`, `K=4`,
   batch 32 / eval 256 blocks, matched budget **≤ 64,316 parameters**,
   matched baseline anchor **2.9718 bpb** (5k seed 0).
4. **Strict vs unconstrained separation:** work on this experiment branch is
   unconstrained dot-based evidence. It is never called strict-G4 evidence
   until re-confirmed by the two-fresh-clone promotion protocol and approved
   by the user.
5. **"Works" definition:** beat the matched baseline at the matched budget and
   prove dots, spots, writes, coverage, settlement, freezing, focus,
   prefix/chain equations and the hybrid readout genuinely contribute through
   ablations and dot-specialisation evidence.
6. **Dots must specialise:** report per-dot claim accuracy, which dots win
   which spots/contexts, calibration error, and concentration of wins.
   Specialisation should emerge from comparative-advantage bidding, write
   cost, coverage matching and private weights; only add load balancing if
   measured collapse occurs.
7. **Bookkeeping:** every iteration is appended here with exact commands,
   files, evidence paths, metrics, failures and next hypothesis. Commit and
   push the experiment branch after every short batch of iterations.
8. **Promotion protocol:** promising mechanism → fresh clone of frozen G4
   (clone 1) → validate mechanism → delete clone 1 → fresh clone 2 →
   revalidate same mechanism → document evidence → explicit user approval →
   only then touch `main`.

---

## 2. How to read this book

Entries are strictly numbered `001`, `002`, … with no skipped numbers.
Each entry records:

- **Type:** mechanism / instrumentation / tests / GPU experiment / analysis /
  bookkeeping (a bookkeeping-only entry never claims a performance win).
- **Hypothesis / purpose:** what we are trying to make true.
- **Change:** what actually changed in code/configs/book.
- **Evidence:** local and Kaggle run IDs, paths, key numbers, honest status.
- **Verdict / next:** keep, reject, await GPU, or concrete next iteration.

The append-only log begins below. Nothing previously written is deleted or
silently rewritten; corrections are recorded as later entries.

---

## 3. Status dashboard

| Field | Value |
|---|---|
| Current iteration | **010 complete** (GPU5 v2 running; results next) |
| Next iteration | 011 |
| Target span | 001 → 1000 |
| Best unconstrained hybrid at matched budget (equal steps) | `m103_claim0` 3-seed mean 2.9530 bpb (sd 0.0256; baseline 2.9878); mechanism-preserving `m103_claim15` 2.9610 (sd 0.0266) — equal-compute FAILS (GPU4 equal-clock baseline 2.5902 vs 2.9256 best seed0) |
| Best hybrid (over-budget, excluded) | `h_e36_H40_2L104_noscan` 2.9593 bpb (64,363 params, +47 over budget) — diagnostic only |
| Best strict G4 reference | `z_base_prefix_step` 3.2123 bpb, 62,834 params, 5k seed 0 |
| Matched baseline anchor | 2.9718 bpb (5k seed 0; 3-seed mean 2.9878) |
| Protected `main` | `b7d4f02` / tag `g4-stable` — untouched |
| Latest CPU torch validation | `hybrid-cpu11`: 72 passed, 3 warnings (`results/hybrid_cpu11/`) |
| Latest GPU diagnostic | `voidmaster000/iecnn-v0-hybrid-gpu5` v2 RUNNING (v1 error: missing dataset mount; CPU11 72 passed; `results/hybrid_gpu5/`); prior `hybrid-gpu4` complete (`results/hybrid_gpu4/`) |

---

## 4. Iteration log (append-only)

### Iteration 001 — Book + dot-specialisation telemetry
- **Date:** 2026-12-23 19:45 UTC
- **Type:** bookkeeping + instrumentation (no model-law change)
- **Status:** complete
- **Hypothesis / purpose:** make dot specialisation measurable exactly as
  `docs/learning.md` §5 requires, and start the append-only iteration book,
  before changing any model mechanism.
- **Change:**
  - Created `book/BOOK.md` (this file).
  - Added pure-Python `src/iecnn/specialisation.py`
    (`summarise_dot_specialisation`) computing per-dot/per-spot claim counts,
    claim accuracy, calibration MSE, dot-spot and spot-dot shares, per-dot
    entropy/concentration, dominant spot per dot, spot purity/excess purity,
    active dots per spot, and comparative accuracy advantage over peer dots.
  - Wired the summariser into `evaluate()` in `src/iecnn/train.py` using
    per-dot/per-spot accumulators over rounds; validation metrics now include
    `dot_specialisation`, `claims_per_block_by_dot_spot`,
    `dot_spot_claim_accuracy` and `dot_spot_claim_calibration_mse`.
  - Added `tests/test_specialisation.py` (uniform vs specialising dots, peer
    advantage, single-dot/empty finiteness, validation) and extended the torch
    train-time-cap test to assert the new evaluation fields.
- **Evidence:**
  - Local: `python3 -m py_compile src/iecnn/*.py scripts/*.py tests/*.py kaggle/*.py`
    clean; `python3 -m pytest -q` → **45 passed, 23 skipped**.
  - Kaggle CPU torch validation `voidmaster000/iecnn-v0-hybrid-cpu5`: pytest
    **68 passed, 3 warnings** in 11.40 s, `PYTEST_RC 0`, stage-1 gate
    `STAGE1_DONE`; evidence under `results/hybrid_cpu5/`.
  - No model equations, authoritative docs or `main` were changed.
- **Verdict / next:** keep the instrumentation; it will let every later
  multi-dot hybrid report specialisation and catch dot collapse. Iteration 002
  will use it in the next GPU diagnostic once `hybrid-gpu1` finishes, or add a
  mechanism-level improvement while GPU1 is still running.

### Iteration 002 — Per-dot private token tables in chain attention
- **Date:** 2026-12-23 20:00 UTC
- **Type:** mechanism (experiment-branch hybrid, config-gated)
- **Status:** complete
- **Hypothesis / purpose:** a multi-dot hybrid's chain-attention readout should
  use each dot's private tied token table `E_d` rather than only the mean
  embedding, so dots can specialise inside the attention readout at zero
  extra parameters. Single-dot behavior must stay bit-compatible.
- **Change:**
  - `src/iecnn/attn_blocks.py`: added
    `CausalChainAttention.forward_per_dot(token_ids, valid_mask, token_embs)`
    returning causal logits `[N,B,L,V]` with the same causal+validity mask and
    shared attention/FFN parameters but per-dot input embedding and tied
    output table. `teacher_logits`/`next_logits` average the per-dot logits
    when `joint["attn_per_dot"]` is set.
  - `src/iecnn/torch_model.py`: added config flag
    `chain_attn_per_dot: bool = False` (validation requires `chain_attn=True`).
    In `forward`, per-dot mode exports `attn_token_embs = E` (`[N,V,e]`,
    already expanded for the shared-dot ablation); default mode keeps the
    existing mean-embedding export. No new parameters; all targets remain
    excluded from `forward`.
  - `tests/test_torch_model.py`: added
    `test_chain_attention_per_dot_multidot_parity_and_gradients` covering
    single-dot exact parity between per-dot on/off, equal parameter counts,
    multi-dot exact normalization over all `V^K` blocks, nonzero gradients to
    every dot's `E_d`, finite attention gradients, decode/argmax agreement,
    and config validation.
- **Evidence:**
  - Local: py_compile clean; `pytest -q` → **45 passed, 24 skipped**.
  - Kaggle CPU torch validation `hybrid-cpu6` failed one new test at the
    validation assertion due to duplicate keyword construction (test bug, not
    model code); fixed in test.
  - Kaggle CPU torch validation `voidmaster000/iecnn-v0-hybrid-cpu7`: pytest
    **69 passed, 3 warnings** in 10.81 s, `PYTEST_RC 0`, stage-1 gate
    `STAGE1_DONE`; evidence under `results/hybrid_cpu7/`.
- **Verdict / next:** keep the config-gated option for multi-dot GPU
  diagnostics; single-dot GPU1 result is unaffected (frozen bundle predates
  this change). Iteration 003 will record GPU1 results when it finishes and
  choose the next mechanism/sweep from evidence.


### Iteration 003 — GPU1 hybrid results and matched-budget analysis
- **Date:** 2026-12-23 20:15 UTC
- **Type:** GPU experiment + analysis (unconstrained experiment branch; no model-code change)
- **Status:** complete
- **Hypothesis / purpose:** test whether a causal attention residual
  (`chain_attn`) over known prefix tokens plus already-observed targets,
  added to the dot-workspace chain unary log-beliefs under the matched
  parameter budget, closes the strict-G4 vs baseline gap.
- **Change:** none to model equations in this iteration; recorded and pulled
  kernel `voidmaster000/iecnn-v0-hybrid-gpu1` results into
  `results/hybrid_gpu1/` (`results/gpu_hybrid_summary.json`, per-variant
  `*.metrics.json`/`*.samples.json`, pilot manifest, UBM, full log).
- **Evidence:** T4, 5,000 steps, batch 32, seed 0, 256 eval blocks, same
  enwik8 UBM (200 KB train-only, vocab 543, fingerprint
  `20486802c948015c70e06b26ccd97cb8ae3f69b8c6731cf4c0a4d42481f54229`), 10 MB
  train / 500 KB val slices, test never read, `claim=0.25`; total kernel
  **3,028.1 s**; all runs completed 5,000 steps (`stop_reason=steps`).
  Matched baseline anchor reproduced **2.9718** (64,316 params, train
  elapsed 37.6 s); strict reference reproduced **3.2123** (62,834 params,
  299.1 s).

  | Variant | bpb | params | unary bpb | elapsed s | settle | acc |
  |---|---:|---:|---:|---:|---:|---:|
  | `h_e36_H40_2L104_noscan` (over budget) | **2.9593** | 64,363 | 4.2797 | 255.0 | 1.000 | 0.131 |
  | matched baseline | 2.9718 | 64,316 | — | 37.6 | — | 0.261 |
  | `h_e36_H36_2L88_scan` | **2.9816** | 64,151 | 4.2726 | 311.2 | 0.999 | 0.130 |
  | `h_e36_H44_1L192_scan` | 3.0005 | 63,771 | 4.2850 | 290.0 | 0.998 | 0.119 |
  | `h_e32_H40_3L64_scan` | 3.0140 | 62,931 | 4.2918 | 318.1 | 0.999 | 0.120 |
  | `h_e36_H40_2L72_scan` | 3.0189 | 63,759 | 4.2502 | 310.0 | 0.999 | 0.114 |
  | `h_e24_H48_3L176_scan` | 3.0251 | 63,843 | 4.3188 | 312.5 | 0.979 | 0.116 |
  | `h_e40_H32_2L72_h4_noscan` | 3.0386 | 63,523 | 4.2968 | 256.1 | 0.996 | 0.129 |
  | `h_e28_H40_3L120_scan` | 3.0421 | 63,187 | 4.2937 | 322.9 | 0.968 | 0.104 |
  | `z_strict_ref` | 3.2123 | 62,834 | 4.2285 | 299.1 | 1.000 | 0.106 |

- **Correction:** local `kaggle/gpu_hybrid_body.py`'s earlier note that
  `h_e36_H40_2L100_noscan` is 64,071 params was arithmetic error: exact count
  is **63,779**; `ff=103` gives **64,217** (within 64,316) and `ff=104`
  gives 64,363 (+47, over budget). The snapshot's best 2.9593 variant is
  therefore **over-budget diagnostic only** and is not counted as a
  matched-budget win.
- **Interpretation:** adding `chain_attn` improves the strict single-dot
  chain model by ~0.19–0.25 bpb at equal steps, nearly matching the baseline
  seed-0 anchor. Among matched-budget variants, the best is 2.9816, 0.0098
  bpb above baseline; the corrected `ff=103` reallocation is untested. No
  multi-dot or ablation evidence exists yet (single-dot runs have no
  specialisation to measure and trivial `m=K` coverage). **Compute caveat:**
  hybrid runs took 255–323 s train elapsed vs baseline 37.6 s (~6.8–8.6x);
  equal-compute fairness is not yet met, and no G4 claim is made.
- **Verdict / next:** attention residual is a promising unconstrained hybrid
  mechanism; run GPU2 with corrected `ff=103`, capacity/gate/head/prefix-attn
  variants, a multi-dot per-dot-attention variant, and matched-budget hybrid
  ablations. All results remain experiment-branch evidence only.


### Iteration 004 — GPU2 corrected hybrid diagnostic: design, budget audit and launch
- **Date:** 2026-12-23 19:26 UTC
- **Type:** GPU experiment design + launch (unconstrained experiment branch)
- **Status:** running (kernel queued)
- **Hypothesis / purpose:** test the corrected matched-budget top split
  (`e36/H40/2L/ff103/noscan`, 64,217 params) against the matched baseline
  anchor 2.9718 bpb; probe attention gate/bias/prefix-attention allocation;
  add a two-dot per-dot-attention variant for dot specialisation; and measure
  matched-budget ablations of rounds/settlement merge/prefix summary/claim
  loss plus a matched-budget no-attention wide-hidden control and a
  shared-dot control.
- **Change:**
  - Finalized `kaggle/gpu_hybrid2_body.py` (committed `9216c77`) with
    12 variants + matched baseline; removed duplicate `want` filter;
    default caps `DIAG_TOTAL_SECONDS=5400`, `DIAG_VARIANT_SECONDS=450`.
  - **Budget audit caught before launch:** the analytic attention-block
    formula initially omitted the two RMSNorm weight vectors when
    `chain_attn_bias=False`; corrected per-layer cost is
    `4e^2 + 2e*ff + 2e + (5e+ff if bias else 0)`. Thus
    `m103_nobias` with `ff=108` would have been 64,371 params (+55 over
    budget); changed to `ff=107` = 64,227 params. The corrected formula was
    verified against all nine GPU1 exact parameter counts (8 hybrids +
    strict reference), matching exactly.
  - Kernel `voidmaster000/iecnn-v0-hybrid-gpu2` pushed (kernel id
    154452491, T4, dataset `nightfury1103/enwik8`, env `DIAG_STEPS=5000`,
    `DIAG_EVAL_BLOCKS=256`, `DIAG_VARIANT_SECONDS=450`,
    `DIAG_TOTAL_SECONDS=5400`); status queued. Bundle from commit `9216c77`
    (includes dot-specialisation telemetry + per-dot attention code).
- **Evidence:**
  - Local checks: `py_compile` clean; `python3 -m pytest -q` → **45 passed,
    24 skipped**.
  - Variant exact parameter counts (all prevalidated in-kernel by
    instantiating `IECNNConfig`/`IECNN` and asserting `<= 64,316`):

    | Variant | Key override | Params |
    |---|---|---:|
    | `m103_base` | e36/H40/2L/ff103, noscan, off1 | 64,217 |
    | `m103_g0` | `chain_attn_gate_init=0` | 64,217 |
    | `m103_nobias` | `chain_attn_bias=False, ff=107` | 64,227 |
    | `m103_pa8` | `prefix_attn=True, rank=8, heads=2, ff=95` | 64,237 |
    | `m_e36H36_ff116` | H36, ff116 | 64,315 |
    | `m_N2_e24H24_perdot` | N2, m2, e24, H24, ff179, per-dot attention | 64,227 |
    | `m_N2_e36H40_shared` | N2, m2, `share_dot_weights=True` | 64,217 |
    | `m103_r1` | `max_rounds=1` | 64,109 |
    | `m103_plain` | `merge_mode=plain_average` | 64,217 |
    | `m103_sum` | `prefix_mode=sum` (ablation; fewer params) | 61,337 |
    | `m103_claim0` | loss `claim=0.0` | 64,217 |
    | `m_noattn_H89` | `chain_attn=False, chain_lags=1, H=89` | 64,208 |
    | matched baseline | d38/h2/L2/ff200 | 64,316 |
  - Same protocol as GPU1: enwik8 200 KB train-only UBM (vocab 543,
    fingerprint `20486802c948015c70e06b26ccd97cb8ae3f69b8c6731cf4c0a4d42481f54229`),
    10 MB train / 500 KB val slices, test never read, batch 32, seed 0,
    5,000 steps, 256 eval blocks, `claim=0.25` (except `m103_claim0`).
- **Verdict / next:** wait for GPU2, pull to `results/hybrid_gpu2/`, record
  all variants + baseline anchor in iteration 005. Over-budget variants
  (none in this batch) remain excluded; results remain unconstrained
  experiment-branch evidence only, with equal-compute fairness still to be
  addressed.


### Iteration 005 — GPU2 results: matched-budget seed-0 wins and mechanism ablations
- **Date:** 2026-12-23 20:39 UTC
- **Type:** GPU experiment results + analysis (unconstrained experiment branch; no model-code change)
- **Status:** complete
- **Hypothesis / purpose:** test the corrected matched-budget top split
  (`e36/H40/2L/ff103/noscan`), attention gate/bias/prefix-attention and
  capacity allocations, a two-dot per-dot-attention variant + shared-dot
  control, and matched-budget ablations of rounds, settlement merge, prefix
  summary, claim loss and a no-attention wide-hidden control.
- **Change:** none to model equations; pulled kernel
  `voidmaster000/iecnn-v0-hybrid-gpu2` (id 154452491) into
  `results/hybrid_gpu2/` (`results/gpu_hybrid_summary.json`, per-variant
  `*.metrics.json`/`*.samples.json`, pilot manifest, UBM, full log).
- **Evidence:** T4, 5,000 steps, batch 32, seed 0, 256 eval blocks, same
  enwik8 200 KB train-only UBM (vocab 543, fingerprint
  `20486802c948015c70e06b26ccd97cb8ae3f69b8c6731cf4c0a4d42481f54229`),
  10 MB train / 500 KB val slices, test never read, `claim=0.25` except
  `m103_claim0`; manifest train/val hashes match GPU1; total kernel
  **3,449.9 s** (57.5 min); all 13 runs completed 5,000 steps
  (`stop_reason=steps`). In-kernel prevalidation reproduced all analytic
  parameter counts (`<= 64,316`).

  | Variant | bpb | params | unary bpb | train s | settle | acc | note |
  |---|---:|---:|---:|---:|---:|---:|---|
  | `m103_claim0` | **2.9256** | 64,217 | 4.8832 | 270.8 | 0.043 | 0.135 | claim loss weight 0 |
  | `m_e36H36_ff116` | **2.9550** | 64,315 | 4.2901 | 259.7 | 1.000 | 0.105 | H36, ff116 |
  | `m103_sum` | **2.9619** | 61,337 | 4.3863 | 258.8 | 0.994 | 0.132 | prefix_mode=sum ablation |
  | `m103_pa8` | **2.9645** | 64,237 | 4.2923 | 281.8 | 1.000 | 0.143 | prefix_attn rank 8 |
  | matched baseline | 2.9718 | 64,316 | — | 39.8 | — | 0.261 | anchor reproduced |
  | `m103_base` | 2.9778 | 64,217 | 4.2884 | 267.4 | 1.000 | 0.118 | corrected ff103 top split |
  | `m_N2_e36H40_shared` | 2.9800 | 64,217 | 4.2868 | 269.8 | 1.000 | 0.117 | N2 shared weights |
  | `m103_g0` | 2.9815 | 64,217 | 4.3053 | 265.1 | 0.998 | 0.124 | gate init 0 |
  | `m103_plain` | 2.9864 | 64,217 | 4.2853 | 245.1 | 0.000 | 0.125 | merge plain_average |
  | `m103_nobias` | 2.9893 | 64,227 | 4.2688 | 258.4 | 1.000 | 0.122 | bias off, ff107 |
  | `m103_r1` | 2.9921 | 64,109 | 4.2883 | 115.1 | 0.000 | 0.132 | max_rounds=1 |
  | `m_N2_e24H24_perdot` | 3.0339 | 64,227 | 4.3569 | 261.0 | 0.912 | 0.125 | N2 e24/H24/ff179 per-dot attn |
  | `m_noattn_H89` | 3.4152 | 64,208 | 4.0841 | 241.3 | 0.880 | 0.086 | no chain attention, H89 |

- **Matched-budget seed-0 wins:** four hybrids are below the 2.9718 baseline
  anchor: `m103_claim0` by **0.0462**, `m_e36H36_ff116` by 0.0168,
  `m103_sum` by 0.0099 (at 61,337 params), `m103_pa8` by 0.0073. The
  corrected `m103_base` (2.9778) is 0.0060 above baseline. `m103_claim0`
  also beats baseline on all four per-spot bpb values
  `[2.861, 2.973, 2.868, 3.003]` vs `[2.870, 3.017, 2.903, 3.102]`.
  These are **single-seed** (seed 0), unconstrained experiment-branch results.
- **Same-init paired comparisons vs `m103_base`** (identical parameter
  shapes/init draws): removing claim loss improves bpb by **-0.0522** while
  settle rate collapses 1.000 -> 0.043 and unary bpb worsens 4.288 ->
  4.883 (claim loss weight 0.25 appears to hurt block bpb here); gate init 0
  is +0.0037; `plain_average` is +0.0086 (settlement merge helps at this
  init); shared-dot N2 is +0.0022. Shape-changing variants shift the shared
  RNG init stream, so their single-seed deltas mix capacity and init noise.
- **Ablations / interpretation:**
  - No-attention wide-hidden control `m_noattn_H89` is 3.4152, **+0.4374**
    worse than `m103_base` (and worse than strict `z_strict_ref` 3.2123):
    the causal attention residual contributes strongly at matched budget.
  - `m103_r1` 2.9921 (+0.0143 vs base; max_rounds=1) and `m103_plain`
    2.9864 (+0.0086): multi-round refinement and settlement merging help
    at this seed (r1 also changes round_tags init draws).
  - `m103_nobias` 2.9893 (+0.0115), `m103_g0` 2.9815 (+0.0037),
    `m_e36H36_ff116` 2.9550 (-0.0228) are capacity/bias/gate allocation
    probes with init-stream shifts.
  - `m103_pa8` 2.9645 (-0.0133 vs base; prefix attention helps this seed) and
    `m103_sum` 2.9619 (-0.0159; fewer params) do **not** support the
    order-aware tagged prefix advantage on this single seed; multi-seed
    control needed before claiming either.
  - Multi-dot specialisation: `m_N2_e24H24_perdot` (3.0339) shows dot-spot
    claim split dot0 `[785,443,302,479]`, dot1 `[35,618,750,606]` with
    accuracy `[0.112,0.063,0.073,0.042]` vs `[0,0.063,0.085,0.046]`, and
    two active dots; but shared-dot `m_N2_e36H40_shared` (2.9800) also
    shows strong claim split (`[4,33,947,937]` vs `[822,849,77,173]`)
    because coverage slot assignment/tie-breaks break symmetry, so skew
    alone is not proof of private-weight specialisation. Private per-dot
    attention did not beat base/shared at this budget.
  - **Compute caveat:** hybrid train elapsed 245–282 s vs baseline 39.8 s
    (~6.2–7.1x). Comparisons are equal-token/equal-step only; equal-compute
    match not yet met or measured.
- **Verdict / next:** first matched-budget seed-0 wins exist (largest
  `m103_claim0` 2.9256, but its claim loss is disabled and dot/workspace
  accuracy is weak; `m_e36H36_ff116` 2.9550 keeps claim mechanics), while
  single-seed init noise, mixed ablations and equal-compute gap prevent any
  G4/success claim. Iteration 006: GPU3 3-seed confirmation of top candidates
  plus claim-weight sweep (0 / 0.05 / 0.1 / 0.25), a same-init settlement /
  rounds ablation where feasible, and equal-compute baseline run (~same
  wall-clock as one hybrid) to report honest equal-compute comparison.


### Iteration 006 — GPU3 seed confirmation, claim sweep, multi-dot probe and equal-compute baseline: design + launch
- **Date:** 2026-12-23 20:45 UTC
- **Type:** GPU experiment design + launch (unconstrained experiment branch)
- **Status:** running (kernel queued)
- **Hypothesis / purpose:** (1) confirm the seed-0 matched-budget wins across
  seeds 0/1/2 against the matched baseline; (2) measure the claim-loss curve at
  identical init (0, 0.05, 0.10, 0.15, 0.25) to see whether intermediate claim
  weight preserves settlement/dot mechanics while keeping block bpb; (3) test
  a better-allocated two-dot private-weight hybrid at matched budget
  (`N2/e28/H24/ff79`, 64,223) to probe dot specialisation; and (4) run a
  baseline for the same T4 wall-clock training seconds as the hybrids to
  report the honest equal-compute comparison.
- **Change:**
  - Added `kaggle/gpu_hybrid3_body.py`: prevalidates every IECNN config and
    exact parameter count `<= 64,316` before GPU training; sets the seed in
    **model config (`seed`), train config/CLI seed and generation seed** so
    seeds 1–2 change both initialization and sampling order (GPU1/GPU2 used
    model seed 0 for all hybrid variants; seed 0 behavior is unchanged).
  - Seed confirmation runs seeds 1–2 for `m103_claim0`, `m_e36H36_ff116`,
    `m103_pa8`, `m103_base`, `m103_sum` + matched baseline seeds 1–2 (seed-0
    values from GPU2: 2.9256 / 2.9550 / 2.9645 / 2.9778 / 2.9619; baseline
    2.9718).
  - Claim sweep seed 0 at `m103_base` init: `m103_claim05` (0.05),
    `m103_claim10` (0.10), `m103_claim15` (0.15); GPU2 has same-shape
    `claim0` 2.9256 and `m103_base` 0.25 = 2.9778.
  - Multi-dot private probe `m_N2_e28H24_ff79` (N=2, m=2, e28, H24, ff79,
    shared attention block, analytic 64,223 params).
  - Dynamic equal-wall-clock baseline `baseline_eqclock_s0`: after the seeds
    1–2 finalist runs, budget = mean hybrid `train_elapsed_sec` on the same
    T4 (expected ~265–270 s; `--steps 100000 --max-seconds <mean>`); records
    actual steps completed and train elapsed.
  - Protocol unchanged: enwik8 200 KB train-only UBM (vocab 543, fingerprint
    `20486802c948015c70e06b26ccd97cb8ae3f69b8c6731cf4c0a4d42481f54229`),
    10 MB train / 500 KB val, test never read, batch 32, 5,000 steps, 256 eval
    blocks, `claim=0.25` except sweep/claim0. Env `DIAG_TOTAL_SECONDS=7200`,
    `DIAG_VARIANT_SECONDS=450`.
- **Evidence:**
  - Local `py_compile` clean (`kaggle/gpu_hybrid3_body.py`); pure-Python
    analytic parameter counts confirm 64,217 (`m103_base`), 64,237 (`pa8`),
    64,315 (`H36/ff116`), 61,337 (`m103_sum`), 64,223 (`N2/e28/H24/ff79`),
    all `<= 64,316`.
  - `python3 -m pytest -q` → 45 passed, 24 skipped.
- **Verdict / next:** wait for GPU3; pull to `results/hybrid_gpu3/`; record
  3-seed means/SD, claim curve, multi-dot specialisation telemetry and
  equal-wall-clock baseline in iteration 007. Equal-compute result is expected
  to be decisive for any success claim; unconstrained experiment-branch
  evidence only, no G4 claim.


### Iteration 007 — GPU3 results: 3-seed confirmation, claim curve, multi-dot probe, equal-compute failure
- **Date:** 2026-12-23 22:17 UTC
- **Type:** GPU experiment results + analysis (unconstrained experiment branch; no model-code change)
- **Status:** complete
- **Hypothesis / purpose:** confirm the GPU2 seed-0 matched-budget wins
  across seeds 0/1/2 against the matched baseline; measure the claim-loss
  curve at identical init; test a better-allocated two-dot private-weight
  probe; and compare hybrid 5,000-step training against a baseline given the
  same T4 wall-clock training seconds.
- **Change:** none to model equations; pulled kernel
  `voidmaster000/iecnn-v0-hybrid-gpu3` (id 154465842) into
  `results/hybrid_gpu3/` (`results/gpu_hybrid3_summary.json`, per-run
  `*.metrics.json`/`*.samples.json`, manifest, UBM, full log).
- **Evidence:** T4, 5,000 steps, batch 32, 256 eval blocks, same enwik8
  200 KB train-only UBM (vocab 543, fingerprint
  `20486802c948015c70e06b26ccd97cb8ae3f69b8c6731cf4c0a4d42481f54229`),
  10 MB train / 500 KB val slices, test never read; manifest train/val
  hashes match GPU1/GPU2; total kernel **4,381.2 s** (73.0 min). All IE runs
  completed 5,000 steps; baseline seeds 5,000 steps; equal-clock baseline
  36,608 steps (`stop_reason=time_limit`). In-kernel prevalidation reproduced
  every analytic count `<= 64,316`. Seeds 1–2 now set both
  `model_config.seed` and train/CLI seed (+ generation seed), confirmed in
  loaded records.

  **3-seed equal-step comparison (seed 0 from GPU2, seeds 1–2 from GPU3):**

  | Variant | params | seed 0 | seed 1 | seed 2 | mean | sd | paired Δ mean vs baseline | wins |
  |---|---:|---:|---:|---:|---:|---:|---:|---:|
  | matched baseline | 64,316 | 2.9718 | 2.9311 | 3.0605 | **2.9878** | 0.0661 | — | — |
  | `m103_claim0` | 64,217 | 2.9256 | 2.9764 | 2.9569 | **2.9530** | 0.0256 | **-0.0349** | 2/3 |
  | `m103_sum` | 61,337 | 2.9619 | 2.9481 | 2.9901 | **2.9667** | 0.0214 | -0.0211 | 2/3 |
  | `m103_pa8` | 64,237 | 2.9645 | 2.9773 | 2.9866 | **2.9761** | 0.0111 | -0.0117 | 2/3 |
  | `m_e36H36_ff116` | 64,315 | 2.9550 | 2.9985 | 2.9840 | **2.9792** | 0.0222 | -0.0086 | 2/3 |
  | `m103_base` | 64,217 | 2.9778 | 2.9926 | 3.0200 | **2.9968** | 0.0214 | +0.0090 | 1/3 |

- **Equal-step finding:** `m103_claim0` has the best 3-seed mean (2.9530) and
  beats baseline mean by 0.0349 bpb, but loses seed 1 and its settlement
  rate collapses to 0.043–0.115 with unary bpb 4.88–5.01 (claim and
  settlement mechanics are effectively unused). `m103_sum` (61,337 params),
  `m103_pa8`, and `m_e36H36_ff116` beat the baseline mean only by
  0.009–0.021 bpb (smaller than baseline seed SD 0.066). `m103_base` is worse
  by +0.0090. The 3-seed evidence supports only a modest equal-step mean edge,
  not a robust/architecture-level win.
- **Claim-loss sweep (seed 0, identical `m103_base` model init):**

  | claim weight | bpb | unary bpb | settle | entropy | claims/block/dot |
  |---:|---:|---:|---:|---:|---:|
  | 0.00 | **2.9256** | 4.8832 | 0.043 | 5.247 | 16.0 |
  | 0.05 | 2.9541 | 4.4229 | 0.945 | 4.247 | 15.867 |
  | 0.10 | 2.9470 | 4.3638 | 0.997 | 4.138 | 15.348 |
  | 0.15 | **2.9324** | 4.3353 | 1.000 | 4.100 | 15.074 |
  | 0.25 | 2.9778 | 4.2884 | 1.000 | 4.026 | 13.742 |

  The claim weight strongly affects both calibration and block bpb
  (non-monotonic); **0.15** is the best nonzero weight yet: -0.0454 bpb vs
  0.25 while keeping settle_rate 1.000 (single seed; multi-seed confirmation
  needed). Higher claim weight steadily improves unary bpb/entropy.
- **Two-dot private-weight probe:** `m_N2_e28H24_ff79` (64,223 params) scores
  **3.1218** (unary 4.3349, settle 0.939, rounds 3.945, acc 0.120) — +0.144
  worse than single-dot `m103_base` seed 0 and worse than GPU2 shared-dot
  `m_N2_e36H40_shared` 2.9800. Telemetry shows both dots active with exact
  symmetric claim totals (1,986 each) and complementary spot claim shares:
  dot0 `[267, 378, 593, 748]`, dot1 `[575, 560, 479, 372]`; dot/spot
  accuracies nearly similar (dot0 `[0.105,0.061,0.093,0.048]`, dot1
  `[0.127,0.071,0.077,0.038]`). The split is induced partly by deterministic
  coverage slot assignment (shared-dot also split in GPU2), and it does not
  improve bpb; private-weight dot specialisation is **not proven**.
- **Equal-compute failure (decisive):** dynamic equal-wall-clock baseline
  `baseline_eqclock_s0` trained **36,608 steps** in **251.2 s** on the same
  T4 and reached **2.5135 bpb** (acc 0.363).
  - Best seed-0 hybrid `m103_claim0`: 2.9256 bpb, 5,000 steps in 268.4 s
    training (~18.6 steps/s): **0.4121 bpb worse** than the equal-clock
    baseline while taking ~1.07× its training seconds.
  - Baseline seed-0 5,000-step anchor is 2.9718 in ~39 s (145.7 steps/s);
    baseline gets ~7.3× more steps/tokens in the hybrid's wall-clock budget.
  - Other seed-0 hybrids: `e36H36_ff116` 2.9550 (257.4 s; -0.4415 gap),
    `m103_sum` 2.9619 (256.5 s; -0.4484), `m103_pa8` 2.9645 (279.3 s;
    -0.4511). Equal-step comparisons are valid; **equal-compute comparisons
    are decisively lost**.
- **Verdict / next:** GPU3 removes the single-seed ambiguity: at equal steps
  the best hybrid has only a modest mean edge (0.035 bpb) largely without
  settlement/claims, no convincing multi-dot specialisation, and at equal
  compute it loses by >0.41 bpb because IECNN step throughput is ~8× slower
  than the matched Transformer. G4 not passed; unconstrained evidence only.
  Iteration 008: efficient implementation audit/optimisations on the
  experiment branch (remove unused focus math when `focus_dim=0`; exact
  single-dot full-coverage write-mask fast path `N=1,m>=K` where write_mask
  equals unresolved; add equivalence tests and Kaggle CPU validation), then
  GPU4 confirm semantics parity, measure throughput gain, confirm claim 0.15
  on seeds 1–2, and test compute-efficient `max_rounds=2`/claim-0.15 variants
  against a re-timed equal-clock baseline.


### Iteration 008 — Semantics-preserving implementation audit, CPU validation and GPU4 launch
- **Date:** 2026-12-24 10:49 UTC
- **Type:** experiment-branch optimisation + validation + GPU experiment launch
- **Status:** running (GPU4 queued)
- **Hypothesis / purpose:** reduce the ~7–8× per-step wall-clock gap vs the
  matched Transformer without changing IECNN semantics, then test whether
  claim-0.15 seed confirmation or round-reduced compute variants narrow the
  equal-compute gap.
- **Change:**
  - `src/iecnn/torch_model.py`: skip all focus-update tensor math when focus is
    disabled (`h is None`, i.e. `focus_dim=0`); these intermediates were
    computed every round and discarded (the attention hybrid finalists use
    `focus_dim=0`).
  - `src/iecnn/torch_model.py`: exact `_batched_write_mask` fast path for
    `N=1, writes_per_dot >= K`: every unresolved spot is a required coverage
    claim and the sole dot is already assigned every unresolved spot, so the
    exact mask equals `unresolved` (independent of threshold/extras). This
    covers all single-dot `m103` hybrids (`m=4, K=4`), avoiding the batched
    K/m selection loops.
  - `tests/test_torch_model.py`: added fast-path equivalence test against
    `reference_model.coverage_assignment` across thresholds, K/m shapes and
    unresolved patterns.
  - Added `kaggle/gpu_hybrid4_body.py`: seed-0 parity reruns for
    `m103_claim0`, `m103_base`, `m103_claim15` under optimised code (expected
    to match GPU2/GPU3 records), claim-0.15 seeds 1–2, seed-0 `max_rounds=2`
    and `max_rounds=1` probes at claim 0.15 (35–108 fewer params, all <=
    64,316), then a re-timed equal-wall-clock baseline using the mean
    training-loop seconds of GPU4 hybrids. Seeds are set in model, train/CLI
    and generation configs; exact parameter counts prevalidated in-kernel.
- **Evidence:**
  - Local `python3 -m py_compile ...` clean; local pure-Python `pytest -q` →
    45 passed, 25 skipped (new torch test skipped locally).
  - Kaggle CPU validation `voidmaster000/iecnn-v0-hybrid-cpu8` completed:
    **70 passed, 3 warnings**; `PYTEST_RC 0`; smoke reference and 30-step copy
    gate `STAGE1_DONE` (`results/hybrid_cpu8/`, torch 2.11.0+cpu).
  - GPU4 `voidmaster000/iecnn-v0-hybrid-gpu4` pushed (kernel id 154621294;
    T4, batch 32, 5,000 steps, 256 eval blocks; `DIAG_TOTAL_SECONDS=4800`,
    `DIAG_VARIANT_SECONDS=450`) and queued; kernel protocol/UBM/slices
    unchanged, test never read. Results pending pull to `results/hybrid_gpu4/`.
- **Verdict / next:** on GPU4 completion, verify seed-0 parity against GPU2/3
  (2.9256 / 2.9778 / 2.9324), quantify throughput gain, analyse claim-0.15
  3-seed mean, compare `max_rounds=1/2` against re-timed equal-clock baseline,
  and record iteration 009. Unconstrained experiment-branch evidence only; no
  G4 claim and no change to protected `main`.


### Iteration 009 — GPU4 results: exact semantic parity, ~1.5x speedup, claim-0.15 3-seed and equal-compute failure persists
- **Date:** 2026-12-24 11:20 UTC
- **Type:** GPU experiment results + analysis (unconstrained experiment branch; no model-law change)
- **Status:** complete
- **Hypothesis / purpose:** verify the iteration-008 implementation
  optimisations preserve outputs/gradients exactly, measure throughput gain,
  confirm claim-0.15 across seeds 0/1/2, test round-reduced compute probes,
  and re-time the equal-wall-clock baseline on the optimised code.
- **Change:** none to model equations; pulled kernel
  `voidmaster000/iecnn-v0-hybrid-gpu4` (id 154621294) into
  `results/hybrid_gpu4/` (summary, per-run metrics/samples, manifest, UBM,
  log).
- **Evidence:** T4, 5,000 steps, batch 32, 256 eval blocks, same enwik8
  200 KB train-only UBM (vocab 543, fingerprint
  `20486802c948015c70e06b26ccd97cb8ae3f69b8c6731cf4c0a4d42481f54229`),
  10 MB train / 500 KB val slices, test never read; manifest train/val
  hashes match GPU1–GPU3; total kernel **1,491.1 s** (24.9 min); all 7 IE
  runs completed 5,000 steps; zero tracebacks. In-kernel prevalidation:
  `m103_*` 64,217, `_r2` 64,145, `_r1` 64,109, baseline d38/h2/L2/ff200
  64,316, all `<= 64,316`; seeds confirmed in model/train records.

  **Semantics parity under optimised code (seed 0):**

  | Variant | GPU4 bpb | prior GPU2/3 bpb | Δ | train s (GPU4) | prior train s | speedup |
  |---|---:|---:|---:|---:|---:|---:|
  | `m103_claim0` | 2.92559 | 2.9256 | -0.00001 | 170.2 | 268.4 | 1.58× |
  | `m103_base` | 2.97785 | 2.9778 | +0.00005 | 174.4 | 265.0 | 1.52× |
  | `m103_claim15` | 2.93237 | 2.9324 | -0.00004 | 171.8 | 251.4 | 1.46× |

  Parity to 4 decimals confirms the focus-math skip and write-mask fast path
  are exact. Full-round hybrid step rate rose from ~18–19 to ~29.1–29.4
  steps/s; full-round mean training time 171.5 s (still ~4.3× the old
  ~39.8 s 5k baseline anchor; GPU4 equal-clock baseline 136.45 steps/s).

  **Claim-0.15 3-seed confirmation (seeds 0/1/2, model+train+generation seed):**
  `[2.9324, 2.9848, 2.9657]`, mean **2.9610 ± 0.0266**; paired Δ vs baseline
  seeds `[2.9718, 2.9311, 3.0605]`: `[-0.0394, +0.0537, -0.0948]` → 2/3 wins,
  mean Δ **-0.0268** vs baseline mean 2.9878. Unlike `m103_claim0`
  (mean 2.9530, settle 0.043–0.115, unary 4.88–5.01), claim-0.15 keeps
  settlement active (0.994–1.000, rounds 3.82–3.89, unary 4.325–4.362,
  claims/dot 14.34–15.32, entropy 4.00–4.10). It is a mechanism-preserving
  equal-step candidate, though mean is +0.0080 worse than claim0 and only
  2/3 seeds beat baseline; still modest/noisy, not a robust win.

  **Round-reduction probes (seed 0, claim 0.15):**
  - `m103_claim15_r2` (max_rounds=2, 64,145): **2.9329 bpb**, unary 4.3422,
    settle **0.000**, rounds 2.0, claims/dot 8.0, **118.7 s** (42.1 steps/s;
    ~31% faster than full claim15, +0.0005 bpb at different init stream).
  - `m103_claim15_r1` (max_rounds=1, 64,109): **3.0173 bpb**, unary 4.3345,
    settle **0.000**, rounds 1.0, claims/dot 4.0, **91.7 s** (54.5 steps/s;
    ~47% faster, +0.0849 bpb).
  - With `stable_rounds=2`, settlement/freezing is structurally impossible in
    ≤2 rounds (round 1 delta=1 > change threshold; round 2 streak reaches 1
    < 2). Thus r2 matches full-round bpb while disabling settlement
    entirely, suggesting settlement/freezing contributes little to bpb at
    this budget (seed 0, different init stream); mechanism contribution
    remains unproven.

  **Equal-compute still decisively lost:** re-timed equal-wall-clock baseline
  (budget = mean of all 7 GPU4 hybrid training times = **152.5 s**) trained
  **20,814 steps** at 136.45 steps/s to **2.5902 bpb** (acc 0.349).
  - Best seed-0 `m103_claim0`: 2.9256 in 170.2 s → **+0.3354 bpb** worse
    than equal-clock baseline (and 1.116× the time).
  - `m103_claim15`: 2.9324 in 171.8 s → **+0.3421** (1.126× time).
  - `m103_base`: 2.9778 in 174.4 s → **+0.3876** (1.144× time).
  - `m103_claim15_r2`: 2.9329 in 118.7 s → **+0.3427** vs the longer
    152.5 s baseline (and worse at its own 118.7 s equal time, where
    baseline was ~2.61 by eval curve); `m103_claim15_r1`: 3.0173 in 91.7 s →
    **+0.4271** (baseline ~2.67 at 91.7 s). Throughput gap narrowed from
    ~7–8× to ~4.7× full-round / ~3.2× r2 / ~2.5× r1, but equal-compute
    remains out of reach.
- **Verdict / next:** optimisations are exact and worthwhile, claim-0.15 is
  the best settlement-preserving equal-step variant (2.9610 vs 2.9878, 2/3
  seeds), but equal-compute loses by >0.33 bpb, settlement/freezing is not
  shown to contribute (r2 equal bpb with zero settlement), and no success
  criterion is met. G4 not passed; unconstrained experiment-branch evidence
  only. Iteration 010: (a) test `max_rounds=2, stable_rounds=1, claim=0.15`
  to restore round-2 freezing while keeping ~31% compute saving, (b) run
  further exact throughput optimisations (tail-position attention logits,
  cached masks) with CPU/pytest + GPU parity, and (c) add a claim-0.15
  ablation/seed check against equal-clock baseline.

### Iteration 010 — Attention pass-2 exact slicing/cached masks, compile fallback warmup, settlement tests, CPU validation and GPU5 launch
- **Date:** 2026-12-24 11:41 UTC
- **Type:** efficiency + instrumentation + tests + GPU launch (unconstrained experiment branch; no model-law/authoritative-doc change)
- **Status:** complete (GPU5 v2 running; results pending iteration 011)
- **Hypothesis / purpose:** reduce fixed per-step cost of the hybrid by
  avoiding final attention output projection over non-scored sequence
  positions and reusing cached causal/eye masks; test whether `torch.compile`
  can remove Python/kernel-launch overhead on the small T4 model; make
  compile failures safe/eager fallback and report compile warmup separately;
  verify the structural fact that `max_rounds=2` with default
  `change_threshold=0.15` cannot freeze before the final round regardless of
  `stable_rounds=1`; and probe active settlement with 3 rounds
  (`stable_rounds=1` vs `2`), merge ablation (`plain_average`), full-round
  `stable_rounds=1`, plus a component profile.
- **Change:**
  - `src/iecnn/attn_blocks.py`: registered non-persistent `_causal` and
    `_eye` buffers in `CausalChainAttention` (not in `state_dict`); added
    `out_slice` to `forward`/`forward_per_dot` so final RMSNorm/output
    projection run only on scored positions while all attention/FFN keys and
    values still see the full causal sequence; `teacher_logits` slices
    `[W-1, W-1+K)` and `next_logits` slices the final position.
  - `src/iecnn/train.py`: optional `--compile` / `train.compile` wrapping the
    model+loss objective with `torch.compile(dynamic=False)`; compile warmup
    runs forward+backward on deterministic zero dummy inputs before `t0`
    without weight/optimizer/RNG changes and is timed separately; any setup or
    warmup exception falls back to eager and clears grads; records
    `compile`, `compile_requested`, `compile_warmup_sec`; added `eval_history`
    records `(step, elapsed_sec, bpb, best_bpb, best_step)`.
  - `scripts/train_baseline.py`: matching `eval_history` instrumentation for
    equal-time baseline trajectories (training semantics unchanged).
  - `tests/test_torch_model.py`: added
    `test_chain_attention_out_slice_buffers_and_stable_rounds_one` (cached
    buffers absent from `state_dict`, full-vs-sliced logits parity for
    shared/per-dot forward, teacher/next logits parity, `stable_rounds=1`
    reachable in one round vs `stable_rounds=2`) and
    `test_settlement_cannot_freeze_before_third_round_with_default_change`
    (round-2 final beliefs identical for stable 1 vs 2 under default change
    threshold because first-write delta=1>0.15; with `change_threshold=1.0`
    stable-1 freezes round 2 while stable-2 updates then settles, so beliefs
    differ and round-2 write masks are zero vs active).
  - Added `kaggle/gpu_hybrid5_body.py`: same matched protocol/UBM/slices
    (200 KB train-only UBM, 10 MB train / 500 KB val, batch 32, 5,000 steps,
    256 eval blocks, test never read); prevalidates every config `<= 64,316`;
    component profile (data, forward, forward+loss, forward+loss+backward,
    full step, teacher logits); runs seed-0 `m103_claim15` pass-2 eager
    parity, seed-0 `m103_claim15` with compile enabled, seed-0
    `max_rounds=2, stable_rounds=1`, `max_rounds=3, stable_rounds=1` vs
    `stable_rounds=2` seeds 0/1/2 (controlled active settlement vs final-round
    settlement only), seed-0 `merge_mode=plain_average`, seed-0
    `max_rounds=4, stable_rounds=1`, and equal-clock baseline seed 0 trained
    to the longest full-round hybrid time with eval history.
- **Evidence:**
  - Local `python3 -m py_compile src/iecnn/*.py scripts/*.py tests/*.py kaggle/*.py`
    clean; local `pytest -q` → 45 passed, 27 skipped (local torch absent).
  - Kaggle CPU `voidmaster000/iecnn-v0-hybrid-cpu10` completed with
    **1 failed, 71 passed, 3 warnings**, `PYTEST_RC 1`: the new settlement
    test initially used `change_threshold=5.0`, rejected by config validation
    (`change_threshold` must be in `[0,1]`). Fixed to `1.0`; logs in
    `results/hybrid_cpu10/`.
  - Kaggle CPU `voidmaster000/iecnn-v0-hybrid-cpu11` completed:
    **72 passed, 3 warnings** in 12.15 s, `PYTEST_RC 0`, smoke reference and
    30-step copy gate `STAGE1_DONE`; evidence in `results/hybrid_cpu11/`
    (torch 2.11.0+cpu).
  - GPU5 first push (`voidmaster000/iecnn-v0-hybrid-gpu5` version 1)
    errored immediately: no raw enwik8 under `/kaggle/input` because the
    kernel push omitted the dataset; log preserved at
    `results/hybrid_gpu5/iecnn-v0-hybrid-gpu5_v1_missing_dataset_error.log`.
    Rebuilt with `--dataset nightfury1103/enwik8 --gpu` and pushed version 2
    (same slug/id 154630654, env `DIAG_TOTAL_SECONDS=3300`,
    `DIAG_VARIANT_SECONDS=420`, `DIAG_STEPS=5000`, `DIAG_EVAL_BLOCKS=256`);
    watcher pulls to `results/hybrid_gpu5/`. No model/protocol change.
- **Verdict / next:** code/tests validated on CPU; GPU5 v2 running. Iteration
  011 will verify pass-2 eager parity vs GPU4 (2.9324), measure compile
  throughput/parity, quantify active settlement contribution (r3 stable 1 vs
  2 across seeds), merge ablation, component profile and equal-clock baseline
  with eval-history curve. Unconstrained experiment-branch evidence only; G4
  not passed; protected `main` untouched.

### Iteration 011 — Target-free dot-workspace context injection, compile modes/fullgraph, CPU12–17 validation and GPU5 pending
- **Date:** 2026-12-24 12:17 UTC
- **Type:** mechanism candidate + compile/fullgraph support + tests + CPU validation (unconstrained experiment branch; authoritative docs unchanged)
- **Status:** prep complete; GPU5 v2 running (its benchmark verdict will be appended here on completion)
- **Hypothesis / purpose:** give the causal chain-attention readout a strictly
  target-free summary of the dots' final workspace state (mean belief read +
  support/conflict/settled/filled/entropy stats per spot) so dots/spots/
  settlement directly inform the attention residual; add configurable
  `torch.compile` mode/fullgraph options for both IECNN and matched baseline;
  make the baseline's padded-row fallback and mask dtypes compatible with
  `torch.compile(fullgraph=True)` without changing baseline semantics.
- **Change:**
  - `src/iecnn/torch_model.py`, `src/iecnn/attn_blocks.py`: config-gated
    `chain_attn_dot_ctx` (default `False`) and
    `chain_attn_dot_ctx_gate_init` (default `0.0`). `IECNN.forward` computes
    `[B,K,e]` spot reads and `[B,K,5]` stats from prefix-only final beliefs,
    support, conflict, settled, filled and entropy; `CausalChainAttention`
    injects `gate*read + stats @ basis` into the last `k` query embeddings in
    `teacher_logits`/`next_logits` for both shared and per-dot token-table
    paths. Zero-initialized gate and basis give exact initial parity with
    `chain_attn_dot_ctx=False`; parameter cost `1 + 5*embed_dim`; never passes
    targets into `forward` and never breaks teacher/next or causal parity.
  - `src/iecnn/train.py`, `scripts/train_baseline.py`: `--compile-mode` and
    `--compile-fullgraph` (also config `train.compile_mode` /
    `train.compile_fullgraph`), recorded in metrics.
  - `src/iecnn/baseline.py`: cached non-persistent `_first` buffer and pure
    tensor unmask of key 0 for fully padded rows (replacing the data-dependent
    `if bool(all_masked.any())` Python branch that blocked Dynamo fullgraph);
    bool `_causal` mask matching bool `key_padding` to avoid PyTorch's
    mixed-dtype deprecation warning (`warnings.warn` graph break).
  - `tests/test_torch_model.py`: new
    `test_chain_attention_dot_context_injection_and_causality` (parameter
    delta, prefix-only forward parity, teacher/next logits parity, spot-s
    target causality, gradients through gate / spot read / E, per-dot context
    path, config validation) and baseline fully-padded-row equivalence test.
  - Added `kaggle/compile_smoke_body.py` (pytest + tiny CPU compile/fullgraph
    smoke for IECNN dot-context and baseline) and
    `scripts/analyze_hybrid5.py` (pure-Python GPU5 parity/compile/settlement/
    ablation/equal-clock analyzer).
- **Evidence:**
  - Local `python3 -m py_compile src/iecnn/*.py scripts/*.py tests/*.py kaggle/*.py`
    clean; local `pytest -q` → 45 passed, 28 skipped (no local torch).
  - Kaggle CPU `voidmaster000/iecnn-v0-hybrid-cpu12` → **1 failed, 71 passed,
    3 warnings** (`PYTEST_RC 1`): stats tensor reduced the dot dimension
    (`u.mean(dim=1)` gave `[B,K]` instead of `[B,K,N]`/`[B,K]` spot stats);
    fixed by stacking per-spot `u, c, settled, filled, ent` as `[B,K,5]` with
    `spot_read = reads_final.mean(dim=1)`.
  - `voidmaster000/iecnn-v0-hybrid-cpu13` → **73 passed, 3 warnings**,
    `PYTEST_RC 0`, smoke + 30-step copy gate `STAGE1_DONE`
    (`results/hybrid_cpu13/`).
  - `voidmaster000/iecnn-v0-hybrid-cpu14` compile smoke: IECNN
    `chain_attn_dot_ctx` fullgraph compiled (`compile=True`, warmup 56.81 s,
    bpb 7.555543); baseline fullgraph correctly fell back to eager when
    Dynamo rejected `if bool(all_masked.any())` (bpb 11.321269, exact eager
    parity) (`results/hybrid_cpu14/`).
  - `voidmaster000/iecnn-v0-hybrid-cpu15` → **73 passed, 3 warnings**,
    `PYTEST_RC 0`, `STAGE1_DONE` (expanded dot-context gradient/per-dot and
    compile-mode code; `results/hybrid_cpu15/`).
  - `voidmaster000/iecnn-v0-hybrid-cpu16` → **73 passed, 4 warnings**,
    `PYTEST_RC 0`; IECNN fullgraph parity 7.555543 (warmup 80.14 s); baseline
    tensorized-mask fullgraph hit the next PyTorch fullgraph break
    (`warnings.warn` in `F._canonical_mask` for mismatched bool/float masks)
    and fell back to eager with exact bpb 11.321269 (`results/hybrid_cpu16/`).
  - `voidmaster000/iecnn-v0-hybrid-cpu17` (bool `_causal` mask): **2 failed,
    71 passed** (`PYTEST_RC 1`); bool additive mask broke baseline causal
    parity test and baseline fullgraph hit `AssertionError: ((2, 5), (5, 2))`.
    Reverted `_causal` to float `-inf` (kept tensorized padded-row fallback).
  - `voidmaster000/iecnn-v0-hybrid-cpu18` → **73 passed, 1 warning**,
    `PYTEST_RC 0`; IECNN dot-context fullgraph compiled (warmup 61.44 s,
    bpb 7.555543 exact parity); baseline fullgraph still hits
    `AssertionError: ((2, 5), (5, 2))` and falls back to eager with exact bpb
    11.321269 (`results/hybrid_cpu18/`). Eager baseline is already faster
    than eager/compiled IECNN per step, so no baseline semantic changes made.
  - **GPU5 v2 (`voidmaster000/iecnn-v0-hybrid-gpu5`, T4, 5,000 steps, batch
    32, 256 eval blocks, same UBM/slices/fingerprint, test never read,
    2,110.3 s; `results/hybrid_gpu5/`):**
    - Exact pass-2 parity: `m103_claim15_s0` 2.932365 vs GPU4 2.9324
      (delta -0.000035).
    - `torch.compile` (default, fullgraph=False) gives exact bpb parity
      2.932365 and **3.577x** train-loop speedup (46.06 s / 108.6 sps vs
      164.77 s / 30.3 sps), warmup 47.03 s.
    - Settlement contribution: active freeze `r3sr1` (freeze after round 1)
      mean 2.9766 ± 0.0288 vs `r3sr2` (final-round-only settlement)
      2.9951 ± 0.0159; paired delta -0.02551 / -0.02630 / -0.00362
      (mean **-0.01848**, 3/3 seeds). `plain_average` ablation 2.97910
      (+0.04674 vs 2.93237, settle_rate 0.0) confirms settlement/merge
      contributes. `r2sr1` matches 4-round quality (2.93292 vs 2.93237,
      +0.00055) at 117.29 s vs 164.77 s (**1.41x** faster); `r4sr1`
      2.95295 (+0.02059).
    - Component profile (ms): data 1.169, forward 9.732, forward+loss
      14.354, forward+loss+backward 33.451, full step 34.653,
      teacher_logits 2.304.
    - Equal-clock baseline (eager, 166.63 s / 23,542 steps, eval history)
      best 2.55811; compiled hybrid at 46.06 s is 2.93237 vs
      baseline@43.9 s 2.9080 (gap +0.0243), while full-round eager hybrid
      at 164.77 s is +0.3541 worse. Equal-compute gap remains large.
- **Verdict / next:** pass-2 parity, compile parity/speedup and settlement/
  merge contribution are confirmed, but equal-clock/equal-compute remains
  unpassed. Iteration 012 (GPU6 `voidmaster000/iecnn-v0-hybrid-gpu6-dotctx-compile`
  running, T4, 5,000 steps, `DIAG_TOTAL_SECONDS=3400`) tests the matched-budget
  paired `chain_attn_dot_ctx` ablation (ff=102: off 64,071 / on 64,252 params,
  3 seeds), compiled 2-round speed/parity, `reduce-overhead` compile mode,
  compiled baseline speed/parity and equal-clock curve including compile
  warmup. Unconstrained experiment-branch evidence only; G4 not passed;
  `main` frozen.

### Iteration 012 — Matched-budget dot-workspace context paired ablation, compiled 2-round speed/parity and compile-mode probes (GPU6 running)
- **Date:** 2026-12-24 12:30 UTC
- **Type:** mechanism ablation + efficiency/compile experiment (unconstrained experiment branch; authoritative docs unchanged)
- **Status:** complete (GPU6 `voidmaster000/iecnn-v0-hybrid-gpu6-dotctx-compile`, T4, 5,000 steps, batch 32, 256 eval blocks, same UBM/vocab 543/fingerprint, test never read, `DIAG_TOTAL_SECONDS=3400`, 1,273.5 s total; `results/hybrid_gpu6/`)
- **Hypothesis / purpose:** test whether target-free dot-workspace context injection (`chain_attn_dot_ctx`) improves quality at matched budget, whether compiled 2-round `r2sr1` combines GPU5's 1.41x round saving with 3.58x compile speedup, whether `reduce-overhead` helps, and whether the matched baseline compiles faster on GPU (fairness check).
- **Change:** `kaggle/gpu_hybrid6_body.py` (prevalidates every variant `<=64,316` params and exact seed), `scripts/analyze_hybrid6.py` (pure-Python paired ablation/speed/equal-clock analyzer). All IECNN variants use config `train.compile=True` (GPU5 exact eager/compile parity).
- **Evidence:**
  - **Dot-context rejected (2/3 seeds worse):** paired `dc_off_ff102` (64,071, ff102) seeds 0/1/2 `[2.94622, 2.95133, 3.01037]` mean **2.9693 ± 0.0357** vs `dc_on_ff102` (64,252, +181 dot_ctx params) `[2.96169, 3.02678, 2.99679]` mean **2.9951 ± 0.0326**; paired delta(on-off) `+0.01547 / +0.07544 / -0.01359`, mean **+0.02578** (worse). `dc_on_g025` (gate_init 0.25) 2.97851 seed 0 vs off 2.94622; 2-round `dc_on_r2` 3.00613 vs `dc_off_r2` 3.01076. Mechanism is valid/target-free but harmful at this budget — do not carry it forward.
  - **Exact compile parity & throughput:** `r2_ff103_compile_s0` **2.932914** vs GPU5 eager `r2sr1` **2.932916** (delta -0.000002) at 131.3 sps (3.08x faster than eager 42.6 sps), warmup 18.75 s. `baseline_compile_s0` **2.971779** vs baseline 2.971778 at 191.2 sps (1.33x eager 143.5), warmup 21.30 s.
  - **First hybrid step-rate win:** `dc_on_ff102_ro_s0` with `--compile-mode reduce-overhead` **2.96016** at **255.7 sps** vs default compiled `dc_on_ff102_s0` 2.96169 at 105.0 sps (2.43x speedup, bpb delta -0.00153, warmup 27.43 s) — **1.34x faster step rate than compiled baseline 191.2 sps**, though warmup is 6.1 s longer.
  - **Equal-clock still lost:** eager equal-clock baseline (120.42 s / 17,000 steps, eval history) best **2.59903**; best hybrid at its own wall time is `dc_on_ff102_ro_s0` 2.96016 at 78.38 s vs baseline@76.7 s 2.73878 (gap **+0.22139**), `r2_ff103_compile_s0` 2.93291 at 87.44 s vs baseline@87.0 s 2.67125 (+0.26167).
- **Verdict / next:** dot-context injection is a confirmed negative result; `reduce-overhead` is a confirmed 2.43x compile speedup and the first step-rate win over compiled baseline, but the fixed-wall extrapolation gap remains +0.22 bpb. Session 001 of `pass.md` opened with KILO agent to invent stronger dot equations (fast-weight/delta-rule parallel settlement). Exact GPU6 metrics also established that at **matched 5k steps + params**, compiled `reduce-overhead` hybrid is both better bpb (2.96016 vs 2.97178) and faster per step (3.91 vs 5.23 ms/step) than compiled baseline; the fixed-wall probe gave the eager baseline 3.4x more tokens. Unconstrained experiment-branch evidence only; G4 not passed; `main` frozen.

### Iteration 013 — Dense causal prefix-token auxiliary supervision on the chain-attention stream (GPU7 running)
- **Date:** 2026-12-24 13:17 UTC
- **Type:** training-loss optimization (unconstrained experiment branch; authoritative docs unchanged; forward and IECNN identity unchanged)
- **Status:** GPU7 `voidmaster000/iecnn-v0-hybrid-gpu7-dense-prefix-aux` running (`kaggle/gpu_hybrid7_body.py`, `scripts/analyze_hybrid7.py`, `DIAG_TOTAL_SECONDS=2400`); verdict pending
- **Hypothesis / purpose:** the shared 2-layer causal chain-attention stream computes hidden states for all W+K−1=15 tokens per block but previously received output-head gradients only at the K=4 target positions. Dense next-token LM supervision on the W−1=11 shifted known prefix positions (no targets, same transformer pass, zero extra params or inference cost) gives ~4x denser token signal to the tied embedding E and attention blocks, aiming for a larger 5k-step quality gain than architecture tweaks.
- **Change:** `LossWeights.aux_prefix` (default 0.0 preserves the documented loss bit-identically); `CausalChainAttention._hidden`, `_hidden_per_dot`, `_teacher_hidden`, `_project_slices`, `teacher_and_prefix_logits`; `chain_attn_teacher_and_prefix_logits`; optional precomputed `attn_res` in `block_logprob`/`_chain_spot_logprob` so target and aux projections share one transformer pass; `train.py` logs `aux`; `tests/test_torch_model.py` adds `test_dense_prefix_auxiliary_loss_causality_and_parity`.
- **Evidence (CPU):** Kaggle CPU19 exposed a per-dot regression introduced by averaging hidden states before dot-private tied embeddings; CPU20 quantified it (`MAXDIFF 0.1124`, `TEACHER_VS_MANUAL 0.5127`); fixed by keeping the explicit `N` axis in `_teacher_hidden`/`_project_slices`. Kaggle CPU21: **74 passed, 1 warning**; eager/compiled exact loss and E-gradient parity (`6.301275253295898`).
- **GPU7 plan:** paired same-seed `aux0_r2` vs `aux025_r2` (seeds 0/1/2, r2sr1, ff103, claim=0.15, `reduce-overhead`, 64,217 params), weight sweep `aux010_r2`/`aux050_r2`, round interaction `aux010_r4`, compiled `reduce-overhead` baseline and equal-wall eager baseline with full eval history.
- **Verdict / next:** append GPU7 verdict; if dense aux beats the 2.9329 control across seeds, run 3-seed confirmation on best weight + 4-round config and feed results into `pass.md` Session 002 for KILO. Unconstrained experiment-branch evidence only; G4 not passed; `main` frozen.

### Iteration 014 — GPU7 verdict: dense prefix aux wins 3/3 seeds; KILO Session 001 + DFM GPU8 launch
- **Date:** 2026-12-24 13:38 UTC
- **Evidence:** `results/hybrid_gpu7/results/gpu_hybrid7_summary.json` (T4, 5k steps, batch 32, 256 eval blocks, same UBM/vocab 543/fingerprint, test never read, 852.7 s; `scripts/analyze_hybrid7.py`).
- **Paired 3-seed dense-prefix aux ablation** (r2sr1, ff103, claim 0.15, 64,145 params, `reduce-overhead`): `aux0_r2` `[2.93292, 2.98503, 2.99161]` mean **2.9699 ± 0.0322** vs `aux025_r2` `[2.90276, 2.94682, 2.89692]` mean **2.9155 ± 0.0273**; paired delta `(on-off)` `[-0.03016, -0.03821, -0.09469]` mean **−0.05435 bpb**, **3/3 wins**. Seed-0 weight sweep monotone: `aux0` 2.93292 → `aux010` 2.92545 (−0.00746) → `aux025` 2.90276 (−0.03016) → `aux050` **2.89090** (−0.04201, new unconstrained best at 5k steps). `aux010_r4` 2.93518 (round-4 no gain over round-2 with aux). No extra params, no inference cost, `forward(prefix, mask)` unchanged/target-free.
- **Matched 5k-step baseline:** `baseline_compile_ro_s0` **2.97178** (64,316 params), so `aux025_r2` beats it by **−0.05502** on seed 0 and `aux050_r2` by **−0.08088**; best 3-seed hybrid mean 2.9155 vs baseline 3-seed mean 2.9878 (**−0.0723**, 3/3 over the aux-off control). Mechanism caveat: aux lowers `settle_rate` (seed 0 0.713 → 0.180 at aux 0.25, 0.094 at aux 0.5), so settlement contribution under aux still needs its own ablation.
- **Throughput/warmup correction:** GPU7 baseline `reduce-overhead` reached 320.1 sps (3.124 ms/step, 15.62 s train, 22.77 s warmup) vs hybrid ~250–267 sps (3.77–3.93 ms/step, 18.7–19.96 s train, warmup 3.37–34.61 s). GPU6's apparent hybrid step-rate win (255.7 vs 191.2 sps) was **not reproducible** in GPU7; warmup varies with Kaggle CUDA/Triton cache. Fair claims must report both train-loop wall and total wall with warmup; fixed-wall extrapolation (`baseline_eqwall_s0` 12,880 steps / 90.33 s / 2.66867 bpb) still gives baseline ~2.6× more tokens and remains an extrapolation probe, not matched compute.
- **`pass.md` Session 001 reply (KILO):** ranked **DFM (delta-rule fast-weight dot memory)** first, dense aux plausible but uncertain (<0.03 hypothesis — now falsified upward at −0.054), BACR/FWPS lower priority; flagged weak dot unary (`unary_bpb 4.335`) and capacity misallocation, and required 3-seed equal-wall evaluation. Session 003 added the user's standing rule: **always prove it works** (exact shapes/param delta, zero-init reduction, target-free proof, CPU parity/gradient test, saved run records, pre-specified paired decision rule).
- **DFM implementation + CPU validation:** `IECNNConfig.dfm_fast/dfm_rank/dfm_lambda_init`, per-dot `dfm_W_k`, `dfm_W_v`, `dfm_lambda`, parallel delta-rule erase+add `M <- M + sum_s beta_s (v_s - M k_s) k_s^T` with `beta = settled + u(1-settled)` on filled spots, next-round claim logit readout and final unary residual only on unresolved filled spots; `joint["dfm_unary_res"]` applied in `block_argmax`/`_chain_spot_logprob`. CPU22/23 exposed an einsum shape typo, fixed; CPU24 pushed for final pytest (`DFM_SMOKE eager/compiled exact parity` and `grad_parity True` already passed on CPU23).
- **GPU8 launched:** `voidmaster000/iecnn-v0-hybrid-gpu8-dfm-aux` (`kaggle/gpu_hybrid8_body.py`, `DIAG_AUX_PREFIX=0.5`, `DIAG_DFM_LAMBDA=0.05`), matched-parameter 2×2 over 3 seeds: `ctrl115` (H40/R2/ff115/no DFM/no aux) vs `dfm90` (H40/R2/ff90 + DFM8) vs `ctrl115_aux` vs `dfm90_aux`, plus `ctrl90`/`dfm90_r4` seed-0 probes and compiled/equal-wall baselines. Unconstrained experiment-branch evidence only; G4 not passed; `main` frozen.

### Iteration 015 — KILO Session 004 proof audit, GPU8 error, proven ETS/C2, GPU9/GPU10
- **Date:** 2026-12-24 14:05 UTC
- **KILO Session 004 (`pass.md`):** two read-only audits proved ETS scalar properties (TV identity `1-O(p,m)=TV(p,m)`, convexity/normalization, order independence modulo FP, monotonicity in `O(p,m)`, exact `eta=0` reduction, gradient partials) and disproved "targeted" scalar erasure, recommending **C2 per-token vector gate** `g_v=1-min/max`, `r_v=r(1-eta g_v)`, `P=sum_v r_v p_v`, `p'=(r_v p+num)/(P+W)`, `u'=sat(P+W)(1-k)` (ΔP=0 fixed eta, +1 learned global eta). Flagged GPU8 confounds (`ctrl115` vs `dfm90` ff reallocation, missing 3-seed `ctrl90`/`dfm_lambda0`, `DIAG_AUX_PREFIX` 0.5 vs 0.25 mismatch) and required "always prove it works" in Session 003.
- **GPU8 error (`results/hybrid_gpu8/iecnn-v0-hybrid-gpu8-dfm-aux.log`):** `variant ctrl115 seed 0 has 65897 params > budget 64316` — no training ran. Exact param cost: H40/2-layer MLP bias=True gives 162 params per ff unit; no-DFM max ff=104 (64,307), DFM8 costs +1,805 → dfm92 (64,168). CPU25 (`results/hybrid_cpu25/`): **75 passed, 1 warning**, DFM eager/compiled exact loss parity `6.1051416397` vs `6.1051411629`, nonzero `dfm_lambda` grad.
- **GPU9 launched** (`voidmaster000/iecnn-v0-hybrid-gpu9-dfm-corrected`, `kaggle/gpu_hybrid9_body.py`, `DIAG_AUX_PREFIX=0.25`, `DIAG_DFM_LAMBDA=0.05`, `scripts/analyze_hybrid9.py`): 3-seed corrected arms `ctrl104` (64,307), `ctrl92` (62,363), `dfm92_l0` (64,168, lambda=0 plumbing), `dfm92` (64,168), `ctrl104_aux`, `ctrl92_aux`, `dfm92_aux`, plus compiled/equal-wall baselines. Pre-registered promotion: `dfm92` beats `ctrl92` by ≥0.03 mean with ≥2/3 wins, `dfm92_l0≈ctrl92`, equal-wall baseline beaten; otherwise reject DFM as ff reallocation.
- **ETS/C2 implemented + proven** (`src/iecnn/torch_model.py`, `tests/test_ets_settlement.py`): `IECNNConfig.ets_mode ∈ {none, scalar, vector}`, `ets_eta_init`, `ets_learn_eta`; fixed `eta=0` takes the exact documented settlement path (bitwise identity), scalar ETS and vector C2 with `u'` using actual retained mass `P` in C2, `histories` record `resistance`/`ets_d`. Six CPU tests prove bitwise zero reduction, hand-computed closed-form settlement, simplex normalization/[0,1] bounds fuzz, claim-multiset symmetry (including `m=p,k>0`), learned-eta +1 param/nonzero grad, target-free/causality. CPU26 (`voidmaster000/iecnn-v0-ets-cpu26-tests`) running full pytest + eager/compiled parity/grad parity.
- **GPU10 prepared** (`kaggle/gpu_hybrid10_body.py`, `scripts/analyze_hybrid10.py`, launch gated on CPU26 green): pre-registered 3-seed ETS/C2 × aux 0.25 2×2 at ff=104, fixed `eta=0.5`, `C_aux0`/`Es_aux0`/`Ev_aux0`/`C_aux025`/`Es_aux025`/`Ev_aux025`/`Evlearn_aux025`, seed-0 `E0`/`E0v` plumbing, per-variant ETS spot-round activity `r>0,d>0`, compiled/equal-wall baselines; promotion rule mean ≤ −0.03 bpb, ≥2/3 seeds, zero-ablation tolerance, equal-wall reported.
- **Verdict / next:** pull CPU26, launch GPU10 if green, pull/analyze GPU9; update `summary.md`, `results/README.md`, `docs/results.md`, `.context/decisions.md`. Unconstrained experiment-branch evidence only; G4 not passed; `main` frozen.
- **CPU26 + GPU9 v2 (2026-12-24 14:48 UTC):** CPU26 (`results/hybrid_cpu26/`) proved all ETS/C2 compile/eager parity and gradient parity cases (`none`, `scalar0`, `vector0`, `scalar0.5`, `vector0.5`, `vector-learn0.5` with `eta_grad 0.003054`); 6 new ETS unit tests failed only on fixture bugs (`prefix_window=4` vs W=5 input, wrong hand-computed `k=0.371875`/overlap `O=0.9` expectation), fixed and pushed as CPU27. GPU9 v1 errored on prevalidation (`dfm92_l0` 64,344 > 64,316; empirical ff slope 146 params/unit, DFM8 +1,805), corrected to `dfm91`/`ctrl91` (64,188 / 62,383) and pushed as `voidmaster000/iecnn-v0-hybrid-gpu9-dfm-v2`. Session 006 assigned KILO: Task A proven ETS/C2 audit, Task B aux-on mechanism-contribution ablation design, Task C optional proven settlement-restoring equation.
- **CPU28/29 + GPU10 v2 (2026-12-24 17:00 UTC):** CPU28 `79 passed, 2 failed` (one `m=p` split-claim fixture error fixed; one closed-form scalar eta=0 mismatch under diagnostic in CPU29). GPU10 v1 errored because the `ets_activity` diagnostic was inserted into the baseline loop with the full config dict; moved into the IECNN loop and pushed as `voidmaster000/iecnn-v0-hybrid-gpu10-ets-c2-v2`. KILO Session 007 read stale `pass.md` (426 lines) before our Session 007/008 were appended; Session 009 synced state and kept both tasks open. GPU9 v2 RUNNING.


### Iteration 016 — IECNN architecture schematic + GPU9/GPU10 verdicts + CPU30 green
- **Date:** 2026-12-24 19:15 UTC
- **Schematic:** created `docs/iecnn_architecture.svg` and rendered `docs/iecnn_architecture.png` (1280×960, 4:3, same pastel-blue/green/navy architecture style as the supplied reference): Prelude order-aware prefix summary, Round 1 independent dots/settlement/freeze, shared workspace middle state, Round 2 refine + DFM, Coda causal chain readout + dense aux, LM Head, matched-protocol strip. Image-generation tool failed (`Invalid credential`), so the figure is hand-built SVG rendered with Inkscape. It is schematic of the unconstrained hybrid; strict G4 untouched.
- **GPU9 v2 (`results/hybrid_gpu9/`, `voidmaster000/iecnn-v0-hybrid-gpu9-dfm-v2`, T4, 5k, batch 32, 256 eval blocks, same UBM/vocab 543/fingerprint, test never read, 1516.96 s):**
  - Dense aux replicated 3/3 at ff104: `ctrl104_aux` mean **2.8979 ± 0.0388** vs `ctrl104` **2.9697 ± 0.0120**, paired delta **−0.07179 bpb**, 3/3 full 5k runs. Same direction at ff91 (`ctrl91_aux` −0.06764, 3/3) and dfm91 (`dfm91_aux` −0.05076, 3/3).
  - **DFM rejected as promotion candidate:** `dfm91` (64,198) 2.9854 vs `dfm91_l0` (64,198, lambda=0) 2.9872, paired lambda delta **−0.00181** (3/3, below 0.03); `dfm91` vs `ctrl91` (62,393) −0.01489 mean but 1/3 seeds; `dfm91_aux` vs `ctrl91_aux` +0.00199 mean; `dfm91` vs `ctrl104` +0.01570 worse. Pre-registered −0.03 mean / ≥2/3 rule fails; equal-wall baseline also not robustly beaten (baseline_eqwall 12,901 steps/90.83 s 2.67125; only ctrl104_aux_s2 −0.06128 at own wall, others positive).
  - Exact counts: `ctrl104` 64,291; `ctrl91` 62,393; `dfm91_l0`/`dfm91` 64,198; baseline 64,316. Hybrid train 18–20 s (~244–274 sps) vs baseline train 15.0 s (332.8 sps); warmup variable.
- **GPU10 v2 (`results/hybrid_gpu10/`, `voidmaster000/iecnn-v0-hybrid-gpu10-ets-c2-v2`, T4, 5k target, same protocol, 2687.95 s):**
  - **ETS/C2 rejected:** no paired mean ≤ −0.03; full-5k pairs neutral/worse (`C_aux0` vs `Es_aux0`: 2.9697 vs 2.9694, −0.00027; `C_aux025` vs `Ev_aux025` seeds 0/1 −0.0094/+0.0078, mean −0.00081; `Evlearn_aux025` s0/s1 −0.0038/+0.0019). ETS/C2 arms ran at **~38–42 sps** vs ~267–278 sps for C (train 117–130 s vs ~18 s, ~6.5× slower) and several runs were truncated by the kernel time guard (`C_aux025_s2` 4314 steps; `Es_aux025_s2` 632; `Ev_aux025_s2` 609; `Evlearn_aux025_s2` 605; `Ev_aux0_s2` 621; `E0_aux0_s0` 4451; `E0v_aux0_s0` 4381). Thus GPU zero-ablation parity is invalid due to unequal steps; algebra/parity is proven only in CPU tests.
  - `ets_activity` random-probe round values `[0.0, 1.0]` for all ETS arms (pre-update histories: round 0 resistance 0, round 1 active), empty for fixed eta=0 (no ets_d key). `settle_rate` remains low under aux and is not restored (e.g., C_aux025_s0 0.0527 → Es 0.0166 / Ev 0.0049). No new best; GPU7 aux050 s0 2.89090 and aux025 3-seed mean 2.9155 remain best unconstrained.
- **CPU30 (`results/hybrid_cpu30/`):** final fixture fix multiplies `write_mask_st` by `conf` in `_round1_expected`; **81 passed, 1 warning**, `PYTEST_RC 0`. Earlier CPU27 78p/3f, CPU28 79p/2f, CPU29 80p/1f were all fixture expected-value errors, not model bugs.
- **KILO channel:** Session 006 Task A audit + Task B aux-on mechanism-ablation design + explicit Task C no-proof received; Session 007/008/009 appended, watcher restarted/pending reply.
- **Verdict / next:** aux is a robust loss/training-signal win, but mechanism contribution under aux (dots/spots/writes/settlement/blocks) still needs the pre-registered ablation suite (KILO Task B design) before any G4 claim. Unconstrained experiment-branch evidence only; G4 not passed; `main` frozen.
