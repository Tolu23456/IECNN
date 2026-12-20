# summary.md   (READ THIS FIRST. Keep under ~150 lines.)
Last updated: 2026-12-20 15:10 UTC   |   Session #: 1

## 1. GOAL
Fix clean-lane diagnostics bugs and physically remove all dot shortcut/bypass
mechanisms from IECNN itself (not only guard them in `clean_mode`), while
preserving live clean mechanisms and the pre-existing uncommitted hybrid
deletion / Rust UBM / SwiGLU work. Old configs that actively request a removed
mechanism must fail loudly at construction. New request: prototype proposed
Design 1 (multi-timescale recurrent dots) in GitHub. Do not commit/push local
`main`.

## 2. CURRENT STATE
HANDOFF: Shortcut removal + Design 1 + fused read complete/CI-validated;
balanced-consensus full clean A/B complete and NEGATIVE (worse bpc, usage
collapsed); baseline routing analysis complete (effective dots ~2 useful:
dot 3 dominant, dot 0 minority/rescuer, dots 1/2 weak). Local `main`
uncommitted at `da0a3fd`.
DONE (all uncommitted; HEAD still `da0a3fd`):
- Diagnostics: `diagnostics/clean_lane.py::_pairwise_js_batch()` now returns
  summed per-position JS so the accumulator divided by total positions is
  batch-size invariant. Clean diagnostics read path simplified to contiguous
  static-query window read. State-cosine bug was already fixed in `da0a3fd`;
  regenerate diagnostics on a torch host rather than re-fixing.
- Removed globally from IECNN: suffix/global-copy family and `copy` plumbing;
  `ngram_bias`; `id_lags`/`_id_code`/`ctx_add`; `k_lag`; content/induction query
  paths (`q_shift`, `query_from_input`, `query_per_dot`, `dynamic_query`,
  `w_qi`, `_query_add`, `u_q`, `q_add`); global/prefix read family
  (`global_read`, `global_exact`, `global_linear`/`gla`, `global_decay*`,
  `read_schedule`, `scan_mode`, `break_scan`, `_prefix_sum`, `_global_ctx*`,
  `_full_kv`, `g_glob`, `g_decay`, `full_k`/`full_v`); `input_res`; slot table;
  `head_skip`; `dot_dist_bias`/`dist_bias`; alternate windows (`bands`,
  `hybrid`, `quad`, `window_reach`, `window_local`); `use_messages`/
  `models/messages.py`, `share_cell`, `pool_first`, `share_out`.
- `models/region.py::_reject_removed_mechanism_keys(m)` runs at start of
  `Region.__init__` and rejects active/non-default removed keys with
  `ValueError("removed IECNN mechanisms are no longer available; delete these
  model config keys: ...")`.
- Remaining non-shortcut legacy branches kept, still rejected by `clean_mode`:
  `no_lag0`, `secluded` read, multi-head read, `k_residual`, verifier, reread,
  `read_ln`/`head_ln`, `head_last_only`, `interleave`, `gate_agree`,
  `head_untied`, `head_rank`, and hidden-head/SwiGLU path (`_post`, `post_glu`,
  `head_post`, arm `iecnn-n3-x5-p1-ln-decay-d128-w341-rr2-c-glu`).
- No learned/fused base embeddings. Python UBM canonical; Rust UBM std-only /
  opt-in preserved.
- Cleaned: `models/dot.py`, `models/region.py`, `models/iecnn.py`,
  `models/generate.py`, `diagnostics/error_correlation.py`, `scripts/diagnose_all.py`,
  `train/train.py`, `train/profile_step.py`, `server/static/app.js`, active
  configs, `scripts/arm_specs.py`, `scripts/ab_small.py` (live arms only plus
  GELU/SwiGLU frontier arms), `scripts/mk_kernel.py`, `scripts/probe_population.py`,
  `scripts/probe_generation_ablation.py` (dot-ablation only), `scripts/flops_audit.py`,
  `scripts/throughput.py`, `scripts/prof_step.py`, `scripts/dot_report.py`,
  `scripts/probe_channels.py`, `scripts/sample_long.py`, `scripts/name_weights.py`.
- Deleted obsolete modules/scripts/tests: `models/messages.py`,
  `diagnostics/message_influence.py`, `tests/test_messages.py`,
  `tests/test_e13_slot_table.py`, `tests/test_query_per_dot.py`, plus the
  pre-existing hybrid-deletion files already in worktree. Kept
  `scripts/probe_copy_prime.py`, `probe_copy_teacher.py`, `probe_ts_quality.py`
  because `tests/test_copy_names.py` imports them. Kept historical
  `configs/e3_messages.yaml`/`e13_slot_table.yaml` as loud-failure fixtures;
  `configs/e4_decorrelation.yaml` now inherits `e2_regions.yaml`.
- Tests updated: `test_lite.py`, `test_clean_lane.py`, `test_flag_guards.py`,
  `test_dot.py`, `test_k_residual.py`, `test_preflight.py`,
  `test_utils_and_config.py`, `test_server.py`.
- Active docs updated to as-built state: `README.md`, `RUNBOOK.md`,
  `docs/architecture.md`, `docs/clean_lane.md`, `scripts/README.md`.
  Historical `docs/why_behind.md`, `docs/lean_iecnn.md`, `docs/protocol.md`
  got removal-note banners only. `DECISIONS.md`, `STATUS.md`, `reports/`,
  `ideas/`, `papers/`, `results/` untouched.
- Checkpoint key audit: `/tmp/opencode/clean-s0_out/run/checkpoint.pt`
  (step ~3001, clean run stopped at checkpoint_snapshot en route to 50000)
  state_dict contains only live clean keys, no removed-mechanism parameters.
- Validation done: `py_compile` all packages OK; torch-free pytest subset passes
  (139 passed, 5 skipped); `cargo test --manifest-path UBM/Cargo.toml --offline`
  passes (4 tests); `git diff --check` clean; all active configs pass
  `_reject_removed_mechanism_keys`, only historical `e3`/`e13` reject;
  `scripts/flops_audit.py` runs torch-free.
- GitHub Actions validation via temporary branch `ci/test-cleanup` at commit
  `499800e` PASSED: run 50352290720 (tests job 155332446170, 314 passed,
  7 skipped; 4 Rust profile-dependent integration tests skipped because
  Python 3.11/unicode 14 differs from committed Rust tables built with
  Python 3.15/unicode 17; mismatch handling tests still pass). Temporary
  remote branch deleted; local `main` remains uncommitted at `da0a3fd`.
- Prototype Design 1 implemented as opt-in `model.state_banks` (default 1 =
  bit-identical baseline, no extra parameter): `DotPopulation` partitions the
  carried LUG state into `state_banks` contiguous channel banks with learned
  per-bank decay-logit bias (`state_decay_logit`, shape [P,N,banks], init
  linspace(-4,4) fast->slow; requires cell=lug + state_carry + d_s divisible).
  Existing p_out/c_w/g_w act as learned bank readout. Wired through
  `models/region.py`, `scripts/arm_specs.py`; config
  `configs/clean_ubm_multiscale.yaml` (`state_banks: 4`) and fast CPU overlay
  `configs/proto_small.yaml` (clean dim floors d128/dq32/dv64/ds128, corpus
  v0, seq64, batch4; not for clean_runner because corpus=v0). Docs updated:
  `docs/clean_lane.md`.
- Prototype validation: local `py_compile`/`git diff --check` clean; torch-free
  tests pass. GitHub Actions temp branch `ci/test-cleanup` commit `6c199fb`
  (parent local `da0a3fd`) tests PASSED: run 50358952864, 316 passed, 7
  skipped in 83.12s. Prototype A/B via `train.yml` workflow_dispatch on that
  branch with `--overlay proto_small.yaml` (clean baseline vs multiscale):
  - 20 steps: baseline val 3.6214 (best 3.58065), multiscale val 3.6979
    (best 3.65941); runs 50358499737 / 50358516203.
  - 100 steps: baseline val 3.32226, multiscale val 3.32008 (runs
    50359041781 / 50359056221).
  - 300 steps: baseline val 3.28030 (best 3.23226 @200), multiscale val
    3.28532 (best 3.23446 @200) (runs 50359538407 / 50359552727).
  Both arms 860,898 vs 860,914 params (+16 decay logits). Short CPU A/B is
  near-noise/slightly favorable baseline at 300 steps; no clear gain proven.
  Temporary remote branch `ci/test-cleanup` deleted after the runs; local
  `main` untouched.
- Kaggle `voidmaster000/iecnn-clean-s0-long-gpu` COMPLETE
  (`/tmp/opencode/clean-s0-long_out`, all JSON/CSV artifacts; full
  `run/checkpoint.pt` re-downloaded, 24,838,325 bytes, sha256
  `23a527b497b1a73cdada8bbd699b14c06f9b81399ffc1f34efaeaa7e61efee5e`).
  Best full-val bpc **1.62361** @ step 39000 (`tau0=0.299`);
  per-pass bpc `[5.812, 5.197, 1.624]`; mean weights
  `[0.211, 0.008, 0.006, 0.774]`, effective_dots **1.55**; read pairwise JS
  ~6e-5; drop-one bpc `{0:1.686,1:1.946,2:1.775,3:2.101}`.
- Balanced-consensus mechanism (opt-in, prob head, default off) implemented:
  `models/consensus.py::compute_weights(..., bias=None)` adds post-temp logit
  offset; `Region` registers buffer `consensus_balance_bias` `[P,N]` only when
  `model.balanced_consensus: true`, uses it in `_pass_consensus`, and after
  each training forward (skipped in eval/dropout/ablation) updates it with
  detached usage error minus uniform (`consensus.balance_rate`, default
  0.001; `consensus.balance_clip`, default 5.0). Rejects hidden head,
  `use_weights=False`, compiled consensus, n_dots<2, invalid rate/clip.
  Config `configs/clean_ubm_balanced.yaml`; docs updated. Tests
  `tests/test_consensus_balance.py` (bias math, default-off state_dict/output
  parity, train-only/clipped updates, weight effect, guards, clean config
  build). CI temp branch `ci/test-balance` commit `d65a27c` run 50506111462:
  **343 passed, 7 skipped**.
- Short CPU A/B via `train.yml` on `ci/test-balance` (`proto_small.yaml`,
  max_steps=300, seed 0): base run 50506444108 final val 3.28030
  (best_full 3.29575, wtH 0.0357); balanced run 50506448963 final val
  3.27985 (best_full 3.29413, wtH 0.03719). Both 860,898 params; difference
  is inside short-run noise (slight edge balanced). Temp branch deleted.
- Matched full clean-lane A/B COMPLETE (2026-12-19/20, commit `0296386`,
  temp branch `ci/clean-balance`, deleted after clone; both Kaggle T4 kernels
  COMPLETE ~02:33 UTC at seed 0 / 25,000 s budget; artifacts
  `/tmp/opencode/ab_bal_base_long`, `/tmp/opencode/ab_bal_long`):
  base (`clean_ubm_single`) best full-val bpc **1.62361** @ step 39000
  (per-pass `[5.812, 5.197, 1.624]`, wtH 0.40659, effective_dots 1.55165,
  mean weights `[0.2115,0.00784,0.00633,0.7744]`, drop-one delta
  `{0:0.0620,1:0.3222,2:0.1510,3:0.4770}`, read JS offdiag mean 0.1236);
  balanced (`clean_ubm_balanced`) best full-val bpc **1.64629** @ step 40000
  (per-pass `[4.819, 5.594, 1.646]`, wtH 2.4e-5, effective_dots 1.00011,
  mean weights `[5e-6,0,4.7e-5,0.99995]`, drop-one delta
  `{0:0.9774,1:0.0002,2:0.3950,3:1.9296}`, read JS offdiag mean 0.2437,
  L_spec ~0.042 vs baseline ~0). Bias saturated at +/-5 while trust-score
  adaptation defeated it and routed ~all weight through dot 3; read diversity
  rose but pooled bpc worsened by +0.02268. Negative result: do not promote
  balanced consensus as implemented (opt-in code remains default-off).
- Baseline routing analysis COMPLETE (2026-12-20, baseline checkpoint
  `/tmp/opencode/ab_bal_base_long/run`, full val, Kaggle GPU inference only,
  script `scripts/analyze_clean_routing.py`, result
  `results/clean_routing_base_s0.json`; temp branch `ci/routing-analysis`
  deleted after use): effective dots fall across passes **3.24 -> 2.32 ->
  1.55**; final-pass mean weights `[0.211,0.0078,0.0063,0.774]`, argmax
  `[10.0%,0.2%,0.08%,89.7%]`; dots 1/2 are <0.01 weight on ~92% of positions
  and have weak standalone bpc at every pass (pass3 `[2.172,4.155,3.773,
  1.690]`). Pooling is rational-ish: gate argmax equals per-position best-NLL
  dot 70.9%, weight on best dot 0.644; same-logit variants pool **1.6236**
  (trained), 1.6475 (gate argmax), 1.6852 (top-2), 1.8919 (uniform), 1.5002
  (oracle best dot, 0.1234 headroom). Dot 0 is a real minority specialist:
  25.4% of positions best, 61.6% have weight >0.1; mean weight 0.339 when
  dot0 correct vs 0.189 wrong; rescues 1556 positions (2.45%). Dot 3's mean
  weight is flat 0.776 correct vs 0.774 wrong; pooled top-1 28.85% > best
  single dot 28.08%. Token classes: dot0 carries more weight on capitalized
  (0.370, and has lower bpc 3.376 vs dot3 3.473) and whitespace (0.278);
  dot3 dominates words/punct (0.76-0.81). Pass 2 anomaly: dot0 standalone
  bpc 4.378 vs dot3 6.090, yet pass-2 gate gives dot3 0.608 vs dot0 0.088.
  Implication: do not force dots 1/2 up (balanced was wrong); baseline is a
  ~2-dot dominant+minority regime, not a degenerate 1-dot collapse.
- Fused window-read design implemented (opt-in, default off): `models/memory.py`
  adds `_window_read_reference` + `window_read(backend=python|rust|auto)`
  (rel embedding as per-slot bias, score softmax on [B,T,N,w], slot-wise value
  contraction, no [B,T,w,D] window materialization); `models/memory_rust.py`
  ctypes autograd wrapper; std-only `memory_rs/` cdylib C ABI fwd/bwd (CPU
  fp32); Region wires `model.fused_read` + `model.window_read_backend`
  (`_compact_memory`, rejects interleave/multihead/non-soft/no_lag0/ref math);
  DotPopulation fused attention branch + `self.span`. Docs updated
  `docs/architecture.md`. New tests `tests/test_memory_fused.py` (old-path
  forward/backward parity, causality, model fwd/bwd parity, config guards,
  Rust kernel parity/auto/missing failure). Local `cargo test --manifest-path
  memory_rs/Cargo.toml --offline` 3 passed; GitHub Actions temp branch
  `ci/test-memory` commit `b4b3856` tests PASSED run 50365824187: 332 passed,
  7 skipped in 63.68s; temp branch deleted, local `main` uncommitted.

## 3. BLOCKED / NOT RUN LOCALLY
- Local Python lacks `torch`/`numpy`, so torch-dependent tests/model
  builds/checkpoint strict-load verification and clean diagnostics
  regeneration cannot run locally. Full pytest passes on Actions (343 passed,
  7 skipped), including state_banks + fused read + balanced consensus;
  regenerate `/tmp/opencode/clean-s0_out/clean_diagnostics.json` on a torch
  host.
- Worktree had pre-existing uncommitted hybrid-deletion/Rust-UBM/SwiGLU edits
  before this task; keep them, do not revert or commit.

## 4. KEY FILES
- `models/region.py`: guard + cleaned `Region`, `_window_memory`/`_compact_memory`,
  `_window_offsets`, `_project_keys`, `fused_read`/`window_read_backend`, hidden `_post`.
- `models/dot.py`: cleaned `DotPopulation`; fused attention branch + `self.span`.
- `models/memory.py` + `models/memory_rust.py` + `memory_rs/`: fused read
  reference, ctypes autograd wrapper, Rust CPU fp32 kernel.
- `diagnostics/clean_lane.py`: fixed JS accumulation; `read_window` metadata.
- `scripts/arm_specs.py`, `scripts/ab_small.py`: live signatures/arms only.
- `scripts/analyze_clean_routing.py` + `results/clean_routing_base_s0.json`:
  baseline per-pass routing/per-dot diagnostic and output.
- `scripts/clean_runner.py`, `scripts/mk_clean_kernel.py`: live clean infra.
- `configs/e3_messages.yaml`, `configs/e13_slot_table.yaml`: historical
  loud-failure configs.

## 5. NEXT MOVE
- Do not retry balanced/fixed-usage consensus; baseline analysis shows the
  forced dots (1/2) are genuinely weak. The baseline router is ~2-dot
  effective with 0.123 bpc oracle-dot headroom and flat trust on dot 3.
- Preferred next clean experiment: matched full clean A/B of the
  already-implemented `state_banks: 4` (`configs/clean_ubm_multiscale.yaml`)
  against the completed baseline (1.62361 at seed 0 / 25,000 s), testing a
  temporal-memory hypothesis independent of routing.
- If a routing mechanism is revisited, target signal-dependent trust / soft
  selection or dot-0/dot-3 capacity, not a detached uniform-usage offset.
- Do not commit/push local `main` (HEAD `da0a3fd`, all work uncommitted).
