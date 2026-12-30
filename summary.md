# summary.md   (READ THIS FIRST. Keep under ~150 lines.)
Last updated: 2026-12-30   |   Session #: 3 (G4-open pack P02)

## 0. G4-OPEN PACK STATUS
- Build pack imported at `pack/`; tag `g4-stable` recreated at `b7d4f02` with owner approval; branch `experiments/g4-open` created from it. `main` untouched.
- P00 Orient complete (`pack/reports/P00_orient.md`): local unittest 61 run / 40 passed / 21 skipped (torch absent), smoke reference pass.
- P01 CI complete (`pack/reports/P01_ci.md`): GitHub Actions workflow on `experiments/**` installs CPU torch, runs pytest (63 passed, 4 warnings), smoke reference, 30-step copy gate, uploads logs artifact. Leakage test in `tests/test_leakage.py` proven to fail on injected future-target leak (run 52740830303 red) and pass after removal (run 52741045826 green).
- P02 Reproduce complete (`pack/reports/P02_reproduce.md`): Kaggle T4, 5,000 steps, seed 0, exact configs. IECNN `z_base_prefix_step` **3.2123 bpb** / **62,834 params** (wall 363.4 s); matched baseline **2.9718 bpb** / **64,316 params** (wall 64.9 s); both within 0.03 (effectively exact), steps completed 5000. Records: `results/p02_reproduce/` (summary, manifest, UBM, both metrics, kernel log). Next: P03 Noise. Working rules: `pack/AGENT_RULES.md`, target `pack/specs/TARGET.md`.

## 1. GOAL
Build pure **G4 IECNN** strong enough to beat the matched Transformer on enwik8 under the documented protocol (G4 **not yet passed**). Strict bans (no attention, softmax token-mixing, GRU/LSTM, MLP blocks or transformer blocks in the IECNN core; vocabulary belief normalization `Bel`/softmax allowed) define G4. Stable G4 is frozen on protected `main`; experimental work runs on separate branches/worktrees cloned from frozen G4, with unconstrained dot-based IECNN used to discover mechanisms. "Works" means beating the matched baseline at the tested matched budget **and** proving dots/spots/writes/settlement/blocks/ablations genuinely contribute. Port a mechanism only after two fresh-clone confirmations, documentation and explicit user approval. Local host is pure Python (no PyTorch); all PyTorch execution is on Kaggle (CPU validation kernels, T4 GPU runs).

## 2. CURRENT STATE
- **Stable G4 frozen on protected `main`** (cleanup commit tagged `g4-stable`): pure documented IECNN with dots, spots, workspace writes/coverage, settlement/freezing, focus, documented tagged prefix fold+last+prev (+ optional `prefix_recurrent` scan), optional `joint_mode="chain"` with `chain_lags`, bounded recurrence (`chain_recurrent`/`chain_hidden`) and `chain_prefix_step`, and retained ablations. Protection/workflow contract: root `AGENTS.md`.
- Cleanup removed obsolete extension code and attention material from `main`: `attn_model.py`, `tests/test_attn_model.py`, `docs/attention.md`, attention diagnostic kernels, and attention result directories; removed optional knobs `prefix_lags`, `prefix_conv_*`, `prefix_pair_*`, `prefix_recent`, `read_temperature`, `output_bias`, `readout_skip`, `lambda_proposal`/proposal code, `joint_mode="mrf"`, `pair_per_dot`, `chain_context`, `chain_ctx_every_step`, `chain_prefix_residual`, `chain_unary_scale`. Archived attention work stays on branch `experiments/unconstrained-attention` at `f0fc3ad`; never merge it to `main` without explicit permission.
- Docs/tests/configs synced to the cleaned surface: `docs/architecture.md`, `learning.md`, `protocol.md`, `milestones.md`, `results.md`, `docs/README.md`, `README.md`, `results/README.md`, `tests/test_torch_model.py`, `kaggle/gpu_diagnostic_body.py`.
- **Validation on cleaned frozen G4:** local pure-Python `python3 -m pytest -q` → **40 passed, 21 skipped**; `py_compile` clean; smoke reference passes. Kaggle CPU `voidmaster000/iecnn-v0-foundation-cpu29` → **61 passed, 3 warnings** in 7.65 s; smoke reference and 30-step copy stage-1 gate passed (`STAGE1_DONE`). Log/records: `results/foundation_cpu29/`.
- **Strict-IECNN best remains `z_base_prefix_step` 3.2123 bpb** at 5k steps, seed 0 (62,834 params) vs matched baseline 2.9718 -> gap ~0.2405 bpb; P02 reproduced both anchors on T4 (`results/p02_reproduce/`). At 20k strict best `y_f0_rec48_pref36` 3.0753 vs baseline 2.5935 -> gap ~0.482 bpb. Arch7 plateaued at 3.2157. **G4 not passed.**

## 3. KEY FACTS
- Matched protocol: enwik8 mounted `nightfury1103/enwik8`; UBM trained on first 200 KB train only (vocab 543, fingerprint `20486802c948015c70e06b26ccd97cb8ae3f69b8c6731cf4c0a4d42481f54229`); 10 MB train / 500 KB val slices; test never read; `W=12`, `K=4`, context 15; block batch 32 for GPU diagnostics, 256 eval blocks; matched params `<= 64,316`.
- Matched baseline anchors: 5k seed 0 **2.9718 bpb** (64,316 params); 5k 3-seed mean **2.9878**; 20k seed 0 **2.5935**; 20k 3-seed mean **2.6062**.
- Strict best config `z_base_prefix_step`: `e36,H48,focus_dim=0,N=1,m=4,chain_lags=1,chain_recurrent=True,chain_hidden=48,prefix_recurrent=True,prefix_scan_hidden=36,chain_prefix_step=True,claim=0.25`.
- Arch6/arch7 evidence: `chain_prefix_step` gave -0.0472 bpb (3.2595 -> 3.2123); arch7 tweaks all 3.2157–3.2630, no improvement over 3.2123.
- Default `configs/v0_tiny.json`: N=4,K=4,W=12,Rmax=4,m=1,e12,H36, thresholds 0.4/0.35/0.15, stable_rounds=2, tagged prefix, extra_write_threshold 0, loss claim 1/conf .2/bid .2/cost .01/tau .25. Ablation configs cover r1, plain_average, no_cost, no_bid_loss, shared_dots, single_dot, voluntary_extras, order_blind_prefix.
- GPU quota checked 2026-12-30: 20.175 s used / 108,000 s total (refresh 2027-01-02); TPU 0 s used / 72,000 s total. Kaggle kernel flow: `python3 scripts/make_kaggle_kernel.py OWNER/SLUG --body kaggle/<body>.py --title "..." --out-root /tmp/iecnn_kaggle_kernels`; create/save/run via Kaggle MCP or CLI, then download outputs via Kaggle API. GPU runs add `--dataset nightfury1103/enwik8 --gpu`.

## 4. COMPLETED EVIDENCE HIGHLIGHTS
- Synthetic gates (tiny CPU): G3 partial pass — full learns all 3 tasks, multi-round improves pattern/repair, settling/dot specialization observed, full beats baseline on repair only.
- enwik8 pilot (300 steps CPU, 3 seeds): IECNN 4.480 ± 0.003 vs baseline 4.364 ± 0.034 bpb -> G4 not passed.
- enwik8 long (40,000 equal steps, seed 0, 43.9 min < 1 h CPU): IECNN 4.2628 vs baseline 2.7076; prompted completions saved; G4 not passed.
- T4 GPU strict diagnostics: factorized ~4.1–4.3 -> chain ~3.45 -> recurrence ~3.37 -> arch2/3 ~3.33 -> arch5 3.2595 -> arch6 3.2123 -> arch7 plateau 3.2157; longer20k 3.0753 vs 2.5935. Records under `results/gpu_diag_arch{2..7}/`, `results/gpu_diag_longer20k/`, etc.
- Cleaned-G4 validation `results/foundation_cpu29/`: 61 passed, 3 warnings; local 40 passed, 21 skipped.
- Archived unconstrained attention branch (`experiments/unconstrained-attention`) exists only off `main`; strict/unconstrained records must remain separate.

## 5. NEXT MOVES
1. Create a fresh experiment branch/worktree cloned from frozen G4 (`g4-stable`) for **unconstrained dot-based IECNN** experiments. Preserve dots, writes, workspace, settlement/freezing and chain/prefix-spot equations; relax bans only on the experiment branch. Pure-attention `AttnLM` remains a ceiling/reference probe only, never a replacement.
2. Compare variants against strict G4 and the matched baseline on the documented protocol, within `<=64,316` params, same UBM/slices/fingerprint/test-never-read and documented manifests. Keep strict and unconstrained evidence separate.
3. If a mechanism looks helpful, follow the promotion protocol in `AGENTS.md`: fresh clone from G4 → single mechanism test/record → delete clone → second fresh clone → retest same mechanism → document results and ablations in `.context/decisions.md`/docs → obtain explicit user approval before modifying stable G4.
4. After each run sync `summary.md`, `results/README.md`, `docs/results.md` and `.context/decisions.md`; never reuse stale results as G4 evidence.
5. Once G4 passes, delete disposable experiment clones; recreate fresh clones later only if needed. Do not modify protected `main` without explicit permission.

## 6. POINTERS
- Protection/workflow: `AGENTS.md`; authority: `docs/architecture.md`, `docs/learning.md`, `docs/protocol.md`, `docs/ubm.md`.
- Model/loss: `src/iecnn/torch_model.py`, `src/iecnn/losses.py`, `src/iecnn/reference_losses.py`, `src/iecnn/settlement.py`, `src/iecnn/reference_model.py`, `src/iecnn/baseline.py`, `src/iecnn/train.py`.
- Scripts: `scripts/train_iecnn.py`, `scripts/train_baseline.py`, `scripts/run_synthetic_gate.py`, `scripts/make_kaggle_kernel.py`, `scripts/smoke_reference.py`.
- Configs/tests: `configs/v0_tiny.json`, `configs/baseline_tiny.json`, `configs/ablations/`, `tests/test_torch_model.py`.
- Results: `results/p02_reproduce/`, `results/foundation_cpu29/`, `results/gpu_diag_arch7/`, `results/gpu_diag_longer20k/`, `results/gpu_diag_arch6/`, `results/README.md`.
- Archive off `main`: branch `experiments/unconstrained-attention` (commit `f0fc3ad`).
