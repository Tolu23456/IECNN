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
| Current iteration | **004 running (GPU2 queued)** |
| Next iteration | 005 |
| Target span | 001 → 1000 |
| Best unconstrained hybrid at matched budget | `h_e36_H36_2L88_scan` 2.9816 bpb (64,151 params, 5k seed 0; baseline 2.9718) — seed-0 diagnostic only |
| Best hybrid (over-budget, excluded) | `h_e36_H40_2L104_noscan` 2.9593 bpb (64,363 params, +47 over budget) — diagnostic only |
| Best strict G4 reference | `z_base_prefix_step` 3.2123 bpb, 62,834 params, 5k seed 0 |
| Matched baseline anchor | 2.9718 bpb (5k seed 0; 3-seed mean 2.9878) |
| Protected `main` | `b7d4f02` / tag `g4-stable` — untouched |
| Latest CPU torch validation | `hybrid-cpu7`: 69 passed, 3 warnings (`results/hybrid_cpu7/`) |
| Latest GPU diagnostic | `voidmaster000/iecnn-v0-hybrid-gpu2` pushed/queued (T4, 5k, 12 matched-budget hybrids + baseline; kernel id 154452491) — results pending |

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
