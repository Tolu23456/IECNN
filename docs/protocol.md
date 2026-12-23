# Evaluation protocol and milestones

## 1. Data

- Primary benchmark: **enwik8**, canonical byte splits: train `0 .. 90 MB`, validation `90 .. 95 MB`, test `95 .. 100 MB`.
- UBM is learned on the training split only and saved with its training-data SHA-256.
- Validation guides tokenizer size, thresholds, loss weights and early stopping. Test is used only for final milestone reports.
- Text is kept byte-exact. `END` may be inserted between documents; enwik8 is treated as one stream in v0.

## 2. Training examples

- A sample is a prefix window of the `W` true tokens before a target block, and `K` contiguous target tokens.
- Prefix slots before sequence start are padded and masked.
- Targets are never given to the model; they are used only in the loss.
- Validation and test use fixed non-overlapping blocks of size `K` across the stream with true preceding tokens as prefix (teacher-forced prefix, not model-generated).

## 3. Metrics

Primary:

    bpb = (sum of target CE in bits) / (UTF-8 bytes of target content tokens)

where CE in bits = nats / ln 2. Secondary: bits per token, token accuracy, settle rate, average rounds to settle, per-dot claim accuracy/calibration, specialisation concentration, parameters, tokens/sec and memory.

Report mean and standard deviation over seeds. Use at least 3 seeds for final comparisons.

## 4. Baselines and fairness

- Main anchor: a modern reference Transformer trained with the same UBM tokenizer, data, parameter budget, token budget and compute budget. Embedding parameters are reported both included and excluded.
- Baseline block scoring: for a target block with prefix `x_1..x_W` and targets `y_1..y_K`, the causal Transformer receives the teacher-forced input `[x_1..x_W, y_1..y_{K-1}]` and is scored on its last `K` logits against `y_1..y_K`. This is standard next-token prediction with the same block endpoints/target token budget as IECNN and is a strong anchor; IECNN never receives `y_1..y_{K-1}` as input.
- Match training tokens and steps; report both **equal-token** and **equal-compute** (wall-clock or measured FLOPs on the same T4) comparisons. Write per-run records (`*.metrics.json`) with config, seed, UBM fingerprint, parameter count and checkpoint paths.
- The main comparison uses the same tokenizer for both models, so bits per byte is the primary fair metric.
- Ablations of IECNN (implemented as configs under `configs/ablations/`):
  1. `r1.json`: `Rmax = 1` (no multi-round refinement),
  2. `plain_average.json`: weighted-mean merge with `u' = sat(W)`, `c' = 0` (no conflict/inertia settlement law; see docs/architecture.md §4.5),
  3. `no_cost.json`: `lambda_cost = 0`,
  4. `no_bid_loss.json`: `lambda_bid = 0` (no comparative-advantage bid target),
  5. `shared_dots.json`: one parameter set broadcast to all dot slots (diagnostic only; violates the independent-dot design),
  6. `single_dot.json`: `N = 1`, `m = 4`,
  7. `voluntary_extras.json`: `m = 2` with `extra_write_threshold = 0.5`,
  8. `order_blind_prefix.json`: `prefix_mode = "sum"` (permutation-invariant prefix ablation),
  9. UBM versus atomic-only encoding (`max_compounds = 0`).
- No old IECNN results are reused as evidence; all comparisons are rerun under this protocol.

## 5. Gates before scale

### G0 — UBM
Exact byte round-trip on corpus, empty, invalid UTF-8, unseen Unicode and emoji; deterministic parse; fewest-base property checks; artifact save/load; train-only base induction.

### G1 — Settlement
Boundedness, order independence, agreement reinforcement, conflict caution, inertia, freeze, no-claim preservation, completion. Edge cases: one dot, one spot, one round, agreement, full conflict.

### G2 — Mechanics
Shapes, masks, settling, coverage/top-m, finite gradients, deterministic eval, no target leakage (changing target tokens must not change any forward output or claim before loss), tiny-batch overfit test.

### G3 — Synthetic tasks
Pattern continuation, recent-symbol copying, and a task requiring joint block repair (e.g. local constraints across spots). Full rounds must beat `R=1`; contested spots must resolve for at least some examples; dots must show measurable non-identical claim behaviour. Compare with a tiny matched baseline.

### G4 — enwik8 small-scale
Short matched runs against the reference anchor, including ablations and at least 3 seeds for finalists. **Success criterion:** lower validation bpb at matched parameters, tokens and compute, with ablations showing the novel components contribute. If G4 fails, revise the design before scaling.

### G5 — Scale
Only after G4 passes: longer runs, larger `N/K/W`, and validation of compute scaling. No capability claims without G4/G5 evidence.

## 6. Configuration surface

All of the following are configurable, selected on validation only:

- `N` dots, `K` spots per block, `W` prefix window, `m` max writes per dot (`N*m >= K`), `extra_write_threshold` (voluntary extra claims must have bid at least this threshold; default `0`), `prefix_mode` (`"tagged"` order-aware default with fold/last/prev, `"sum"` legacy order-blind ablation), `prefix_recurrent` (bounded causal prefix scan), `prefix_scan_hidden` (scan state width; `0` = `e`), `prefix_scan_init_scale`,
- `Rmax` rounds, dot width `e`, hidden width `H`, effective focus width `focus_dim` (`-1` = `H`, `0` disables focus),
- `joint_mode` (`"factorized"` default block product, `"chain"` causal chain listener), `chain_lags` (pair-map lags; `0` requires the recurrence), `chain_recurrent`, `chain_hidden` (`0` = `e`), `chain_rec_init_scale`, `chain_prefix_step` (advance the chain state with the last prefix token before spot 0),
- tokenizer target and UBM base-learning parameters,
- settlement thresholds `theta_u`, `theta_c`, `theta_delta`, `q_req`,
- loss weights `lambda_claim`, `lambda_conf`, `lambda_bid`, `lambda_cost`, `tau`,
- optimiser learning rate, schedule, batch tokens and seed.

Ablation-only switches (`prefix_mode="sum"`, `merge_mode="plain_average"`, `share_dot_weights`) reuse the same surface and do not add new mechanisms.

## 7. Reproducibility

Record config, seed, git commit, UBM fingerprint, dataset split, package versions and checkpoint hash with each run. Never claim a number without its run record. Keep validation/test boundaries fixed. `scripts/prepare_enwik8.py` writes split hashes and the UBM fingerprint to `manifest.json`; `train.py` and `scripts/train_baseline.py` write `*.metrics.json` records next to checkpoints, and prompt completions to `*.samples.json` when `generation.prompts` (or `--prompt`) is supplied. Wall-clock-capped runs must record the cap, `steps_completed`, `stop_reason` and equal-step status for both models (`--max-seconds` implements the cap and stops cleanly after the crossing step).
