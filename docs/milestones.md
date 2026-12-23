# IECNN v0 milestones

Each milestone is a small shippable unit with an explicit acceptance check. Milestones M0–M2 run on the local CPU with pure Python. M3–M5 need PyTorch (GPU/Kaggle T4 for real runs).

**Implementation status (updated 2026-12-23):** M0–M2 code/docs are implemented and locally tested with pure Python. M3 mechanics are verified on Kaggle CPU on the cleaned stable-G4 tree (**61 passed, 3 warnings**; see `results/README.md` and `results/foundation_cpu29/`, including torch forward/backward, retained chain/prefix mechanics, ablations, STE, overfit, baseline, generation and a time-cap/sample smoke test). M4 synthetic gates ran on Kaggle CPU: `full` learns all tasks, multi-round improves pattern/repair, settling and distinct dot claims are observed, and `full` beats the tiny baseline on repair; `plain_average`/`shared_dots` remain competitive on short toy runs. M5 enwik8 pilot ran on Kaggle CPU with recorded UBM/data caps and **did not meet G4** (IECNN 4.480 ± 0.003 vs matched Transformer 4.364 ± 0.034 bpb, 3 seeds). A longer seed-0 enwik8 run (40,000 equal steps, 10 MB train slice, total wall clock 43.9 min < 1 h hard cap) generated prompted outputs but also **did not meet G4** (IECNN 4.263 vs Transformer 2.708 bpb, settle rate 0.0); see [results.md](results.md) and `results/enwik8_long/`. Later T4 GPU strict-IECNN diagnostics reached **3.2123 bpb** at 5k (62,834 params) vs matched baseline **2.9718**, and 3.0753 at 20k vs 2.5935; arch7 plateaued at 3.2157, so **G4 remains not passed**. Stable G4 is now frozen as pure documented IECNN on protected `main`; do not start M6 scale on current evidence. Unconstrained experiments use separate branches cloned from stable G4 (`AGENTS.md`).

## M0 — Documentation and context
Deliverables:
- `summary.md` context map and `.context/decisions.md`;
- `README.md`;
- `docs/README.md`, `ubm.md`, `architecture.md`, `learning.md`, `protocol.md`, `milestones.md` with equations.

Acceptance: docs describe UBM, workspace/dots, settlement, losses, generation, data protocol and gates; links resolve.

## M1 — UBM reference tokenizer
Deliverables:
- `src/iecnn/ubm.py`: lossless byte scanner, base table, canonical fewest-base parser, gain-based base induction, JSON save/load;
- `scripts/train_ubm.py`: train/save/encode/decode CLI;
- `tests/test_ubm.py`.

Acceptance (G0):
- exact round-trip on corpus, empty bytes, invalid UTF-8, unseen Unicode and emoji;
- deterministic parse; fewest-base / longest-left tie-break tests;
- save/load reproduces identical IDs;
- base induction never reads validation/test data (API takes training bytes only).

## M2 — Settlement reference engine
Deliverables:
- `src/iecnn/settlement.py`: `SpotState`, `Claim`, shared mass, merge rule, plain-average ablation, stability/freezing, commit;
- `src/iecnn/reference_model.py`: pure-Python dots, coverage matching, rounds, focus update, final beliefs, generation;
- `src/iecnn/reference_losses.py`, `src/iecnn/metrics.py`: pure-Python objective and metric references;
- `tests/test_settlement.py`, `tests/test_model.py`, `tests/test_reference_extended.py`.

Acceptance (G1–G2):
- bounded and order-independent merge;
- agreeing claims score higher support/lower conflict than conflicting ones;
- inertia, freezing, no-claim preservation, completion;
- degenerate cases (`N=1`, `K=1`, `Rmax=1`) behave;
- reference model produces finite beliefs per spot and every spot is filled after round 1;
- pure-Python loss/metric equations and generation loop match their manual formulas.

## M3 — PyTorch model and loss
Deliverables:
- `src/iecnn/torch_model.py`: batched IECNN forward with independent per-dot parameters, straight-through write masks, settlement, plain-average ablation, shared-dot diagnostic and focus;
- `src/iecnn/losses.py`: all losses from `docs/learning.md` including straight-through masks;
- `src/iecnn/train.py`: training/evaluation loop, block sampling, bpb + secondary metrics logging, checkpoints, JSON run records;
- `configs/v0_tiny.json`;
- `tests/test_torch_model.py`.

Acceptance (G2):
- model runs a tiny batch on CPU (forward + backward) with finite gradients;
- target-perturbation test proves no forward output changes before loss;
- loss matches reference definitions; checkpoints and configs reproduce a run.

## M4 — Synthetic gates
Deliverables:
- `src/iecnn/synthetic.py`, `scripts/make_synthetic.py`: pattern/copy/joint-repair datasets (default gate UBM is atomic/byte-only, `max_compounds=0`, since nested compounds can collapse periodic byte streams into uninformative tokens);
- `scripts/run_synthetic_gate.py`: runs full/ablation/tiny-baseline variants and writes `gate_summary.json`;
- tiny matched baseline (`src/iecnn/baseline.py`, `scripts/train_baseline.py`, `configs/baseline_tiny.json`);
- ablation configs under `configs/ablations/` (`r1`, `plain_average`, `no_cost`, `no_bid_loss`, `shared_dots`).

Acceptance (G3): full model learns at least one synthetic task; `R>1` improves over `R=1`; contested spots resolve; dots are not identical; insights recorded in `.context/decisions.md`.

## M5 — enwik8 pilot
Deliverables:
- `scripts/prepare_enwik8.py`: 90/5/5 MB split, train-only UBM artifact, split/UBM fingerprints in `manifest.json`;
- matched reference Transformer runner (`scripts/train_baseline.py`) and IECNN runner (`scripts/train_iecnn.py` / `src/iecnn/train.py`), same tokenizer/data/budgets;
- result records (`*.metrics.json`: config, seed, bpb, params, compute/elapsed, checkpoint paths) and ablations.

Acceptance (G4): at least short matched runs for full IECNN, `R=1`, plain averaging, no cost, no bid loss, shared dots and the Transformer anchor. Decision gate: scale only if full IECNN is competitive and novel parts contribute; otherwise revise.

## M6 — Scale and report (conditional on G4)
Deliverables: longer runs, 3-seed finalists, test-set report, scaling curves, updated docs and summary. Acceptance: claims backed by recorded runs with uncertainty; no unverifiable superiority claims.

## Local verification commands
- `python3 -m pytest -q`
- `python3 -m unittest discover -s tests -v` (if pytest is unavailable)
- `python3 -m py_compile src/iecnn/*.py scripts/*.py tests/*.py`
- `PYTHONPATH=src python3 scripts/smoke_reference.py`
- `python3 scripts/train_ubm.py --help`
- PyTorch host: `python3 -m pytest -q tests/test_torch_model.py`
- Synthetic gate smoke: `python3 scripts/run_synthetic_gate.py --task copy --steps 20`
- Time-capped train + prompt samples: pass `--max-seconds <sec>` (hard cap; stops after the crossing step and saves best-val state) and config `generation.prompts` or repeatable `--prompt`; completions print and save to `<out>.samples.json`.
- enwik8 prep: `python3 scripts/prepare_enwik8.py --input enwik8 --out-dir data/enwik8`
- Kaggle bundle: `python3 scripts/make_kaggle_kernel.py owner/slug --body kaggle/gates_body.py --title "..."` then `kaggle kernels push -p /tmp/iecnn_kaggle_kernels/slug`; download records with `kaggle kernels output owner/slug -p DIR -o` (followed by JSON records in `results/`).

Hardware note: local host has Python 3.15, 2 CPU cores and ~2.7 GB RAM with no torch; do not install torch locally. PyTorch tests, synthetic gates and the enwik8 pilot were run as Kaggle CPU kernels (torch preinstalled). UBM base induction is slow in pure Python on large corpora; full 90 MB enwik8 UBM artifacts are still pending an optimised/sampled training-only pass, and the recorded pilot explicitly uses a 200 KB UBM training sample / 1 MB train slice.
