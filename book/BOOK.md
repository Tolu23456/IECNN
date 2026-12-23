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
| Current iteration | **002 complete** |
| Next iteration | 003 |
| Target span | 001 → 1000 |
| Best unconstrained hybrid at matched budget | pending `hybrid-gpu1` (strict reference 3.2123; baseline 2.9718) |
| Best strict G4 reference | `z_base_prefix_step` 3.2123 bpb, 62,834 params, 5k seed 0 |
| Matched baseline anchor | 2.9718 bpb (5k seed 0; 3-seed mean 2.9878) |
| Protected `main` | `b7d4f02` / tag `g4-stable` — untouched |
| Latest CPU torch validation | `hybrid-cpu7`: 69 passed, 3 warnings (`results/hybrid_cpu7/`) |
| Running GPU diagnostic | `voidmaster000/iecnn-v0-hybrid-gpu1` — running since ~19:20 UTC |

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
