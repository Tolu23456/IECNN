# `scripts/` index

The current training/measurement pipeline is small. Most of the other files are
**one-off probes** kept so a number in `DECISIONS.md` can be reproduced; they
are not wired into anything. If you only want to run an experiment, read the
first group.

## Live pipeline

| Script | Role |
|---|---|
| `ab_small.py` | **The arm registry + training loop.** `ARMS` is the list of every arm; `main` runs the timed arms, the `ARM_DRY` pre-flight, the pointer audit, and the equal-token summary. |
| `arm_specs.py` | `iecnn(...)` config builder shared by the harness and the kernels. Every mechanism flag is threaded from here. |
| `mk_kernel.py` | Emits a Kaggle kernel for one arm batch. **This is the protocol** (split, env, pre-flight, population audit); never hand-write a kernel. |
| `preflight.py` | Mechanical checks used by the emitted kernel: required source symbols present, `/kaggle/working` lean, `run_bounded` driver timeout. |
| `probe_population.py` | Post-run "what does each dot add": drop-one, alone, effective N, read geometry. Runs automatically at the end of every kernel. |
| `probe_key_geometry.py` | Torch-free weight-space probe: does a per-dot mechanism actually enlarge the key address space? (read axis falsifier). |
| `acc_report.py` | Next-token accuracy for any arm on the standard protocol val slice. |
| `watch_kernel.sh` | Poll a Kaggle kernel, then fetch its outputs. |

## Runner-side tools (need a checkpoint, sometimes a GPU)

`kaggle_runner90.py` (canonical older 90/5 runner), `eval_checkpoint.py`,
`diagnose_all.py`, `dot_report.py`, `export_viz.py`, `generate.py`,
`flops_audit.py`, `mac_table.py`, `throughput.py`.

## Probes (one-off; kept for reproducibility)

`probe_channels.py` **is protected — do not overwrite it.** It is the activation
spectrum/PR probe that the read-axis question was originally measured with.

The rest answer one question each and are cited from `DECISIONS.md`/reports:
`probe_copy_prime.py`, `probe_copy_teacher.py`, `probe_history.py`,
`probe_pointer_rules.py`, `probe_error_by_distance.py`, `probe_entropy.py`,
`probe_frontier.py`, `probe_generation*.py`, `probe_ts_*.py`, `sample_*.py`,
`*_toy.py`, `flavour_probe.py`, `bench.py`, `mc_bench.py`.

## Older generation — read for history, do not start from these

Superseded by `mk_kernel.py` + `ab_small.py`:

- `kaggle_gpu.py`, `kaggle_audit.py`, `kaggle_diag.py`, `kaggle_runner_ts.py`
- `compile_diag.py`, `compile_trace.py`
- `prof_step.py`, `probe_one.py`, `stepcost.py`
- `consensus_ablation.py` (→ `diagnostics/ablation.py`)
- `dot_audit.py` (→ `dot_report.py`)

## Removed

- **2026-12-18:** shortcut-mechanism probes and helpers: `binding_probe.py`,
  `build_copy_index.py`, `compile_repro.py`, `probe_copy_ceiling.py`,
  `probe_copy_gate.py`, `probe_copy_k.py`, `probe_copy_multik.py`,
  `probe_copy_vote.py`, `probe_gate_channels.py`, `probe_gcopy_channels.py`,
  `probe_global_copy.py`, `probe_selection_trained.py`,
  `probe_slope_ablation.py`, `probe_suffix_copy.py`, `probe_idea_a1.py`,
  `probe_idea_a2.py`, `probe_idea_a3.py`. Their target mechanisms were removed
  from IECNN.
- **2026-12-18:** the dormant UBM token-in/byte-out hybrid prototype:
  `finetune_ts_bases.py`, `sample_hybrid.py`, `measure_ubm_hybrid.py`, its
  model modules and its tests.
- **2026-12-10:** `make_paste_back.py`, `run_ladder.py` — two-line
  `raise SystemExit("TODO")` stubs, zero references, unchanged since
  2026-11-01.
