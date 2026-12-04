# A2 — compute cost

**Bottom line**

- At `sc3g4`'s 0.0248 s/step the arm is **dominated by fp32 GEMMs, not launches**: the analytic
  fwd+bwd work is 40.8 GFLOP/step and the post-MLP head alone is 32.2 GFLOP, so at the T4's
  *measured* 2.8 TFLOP/s fp32 GEMM rate those two numbers are 14.6 ms and 11.5 ms — 59% and
  43% of the clock. The remaining ~35–40% is elementwise/normalisation traffic plus per-op GEMM
  inefficiency, which is why no single small op can move the step by more than ~2%.
- The one lever big enough to matter is **dtype**: `train.py` already ships fp16 autocast +
  GradScaler (measured **+21% tok/s** on the earlier GPU arm, and T4 has fp16 tensor cores at
  **21 TFLOP/s vs 2.8 fp32**, same ledger row). Applied to this arm: **−15…−25% s/step →
  +0.008…+0.013 bpc at equal clock**, no parameters, no architecture change.
- The global-index result changes the ranking: the copy block is now ~2% of the step, not the
  4.3–5.1% the windowed compare cost, and **"replace a `[B,T,T]` compare with a gather" is a
  proven cost-negative substitution** (`−0.0005 s/step` at better bpc). The money left in the
  copy path is its dense `[B,T,V]` mixture, not its pointer.
- Trade rate, derived not invented: **1% of step time ≈ 0.0005 bpc** at the 900 s point
  (0.0009 if priced off the transformer's curve). All prices below use 0.0005 and are therefore
  conservative; the derivation is in `## Cost model`.

## Cost model

Arm: `iecnn("lug", True, n_passes=1, n_dots=3, d_s=96, d=128, per_dot_logits=False,
global_read=True, spans=(8,), head_post=512, head_post_layers=5, read_ln=True, head_ln=True,
global_decay=True, reread=2, suffix_copy=4, suffix_copy_slope=True, suffix_copy_global=True)`,
B=32, T=256 → 8,192 rows, V=256. Clock = 0.0248 s/step (`sc3g4`, GPU 360 s screen). MACs/token
from `scripts/flops_audit.py` (x5-rr2 = 829,760); fwd+bwd taken as 3× fwd FLOPs (standard
matmul accounting); GEMM rates from DECISIONS 2026-11-21 (`fp32 matmul 2.8 TFLOP/s, fp16 21.0`).
"Share" is *time*, not MACs: derived as GFLOP ÷ measured rate and normalised to the 24.8 ms
clock; rows marked † have no per-op measurement on this arm and are bounded, not measured.

| component | shape / dtype | FLOPs (fwd+bwd) | launches/step (est.) | share of step time | evidence |
|---|---|---|---|---|---|
| post-MLP head, 5 blocks | `[8192,128]×[128,512]`, `[8192,512]×[512,128]`; fp32 | 32.2 GFLOP (5.37 GMAC fwd) | 10 GEMM + ~15 fused LN/GELU/add | **36–45% (central 43%)** | audit: 655,360 MAC/token = 79.0% of MACs; 32.2/2.8 = 11.5 ms; DECISIONS 11-21 rate row |
| LUG cell (+ gating) | `[8192,131]` → `[8192,~96]`; fp32 | 3.7 GFLOP (75,456 MAC/tok) | ~8–14 small GEMM | 6–10% | audit 9.1% of MACs; odd K=131 lowers GEMM efficiency (use 1.4 TFLOP/s) |
| e_state update | `[8192,96]` GEMMs; fp32 | 1.8 GFLOP (36,864 MAC/tok) | 4–6 | 4–6% | audit 4.4% |
| head (tied embedding) | `[8192,128]×[128,256]`; fp32 | 1.6 GFLOP (32,768 MAC/tok) | 1 GEMM + softmax | 3–4% | audit 3.9%; plus one `[8192,256]` log-softmax |
| reread ×2 | `[8192,128]` + span-8 gather; fp32 | 1.0 GFLOP (21,248 MAC/tok) + ~25 MB traffic | 2×(GEMM + gather) | 2–3% | audit 2.6%; gather traffic ≈ 8,192×2×8×128×4 B |
| window read + wkv | gather `[8192,3,8,{16,32}]`; fp32 | 0.05 GFLOP, **~113 MB traffic** | 2 gathers + 2 bmm + softmax(8) | 1.5–2.5%† | audit 1,152 + 6,144 MAC/tok (0.14%+0.7% of MACs); traffic at 320 GB/s = 0.35 ms |
| global decayed read (cumsum) | `[8192,3,128]` cumsum + decay; fp32 | 0.16 GFLOP (192 MAC/tok) | ~6 | 0.8–1.5%† | audit 0.02%; ~50 MB of [B,T,N,d] passes |
| copy mixture (global arm) | `one_hot` **int64 `[8192,256]`=16.8 MB** + fp32 cast 8.4 MB + 4–6 passes over 8.4 MB = ~75 MB | 0 | ~12–20 (elementwise, one-hot, cast, clamp, log) | **1.5–3%** | global arm is 0.0248 vs windowed 0.0253 → whole block is ≤3%; the windowed form's extra `[B,T,T]` int64 (2×16.8 MB) is the 4.3–5.1% in DECISIONS 11-21 |
| optimizer + clip + SWA (last 55% of steps) | 1.27M params, fp32; ~10 MB state | 0 | ~100 (fused foreach) | 1.5–3% | clip is a global reduction + sync; AdamW touches ~30 MB/step; SWA alone is only ~20 MB = 0.06 ms |
| double softmax on log-probs | `[8192,256]` twice (fwd+bwd) | 0 | ~6 | 0.5–1% | `run()` feeds already-normalised `final_log_probs` to `F.cross_entropy`, which re-runs `log_softmax` |
| **residual**: elementwise/reduction traffic, allocator, launch/sync | — | — | ~350 of them | **≈26–30%** | arithmetic gap: 40.8 GFLOP ÷ 2.8 = 14.6 ms (59%), but the per-row realistic rates above already claim ~66%, so the unattributed non-GEMM remainder is ~26%; DECISIONS 11-15 profiler: memory-traffic amplification, not launch, is the bound |
| **total** | | 40.8 GFLOP | ~500 | **100%** | |

**Trade rate derivation (c900/ev900, both arms, secants in token space).**
`sc3ev`: 109.43M tok @ 1.8124 (ev360) → 274.3–275.0M tok @ 1.7665 (ev900) ⇒
Δbpc/Δln T = 0.0459/0.9216 = 0.0498. `tf-swa-c`: 170.36M @ 1.8667 → 404.77M @ 1.7917 ⇒
0.0750/0.8652 = 0.0867. At 900 s the dot arm is 275M tok, so 1% of wall clock = 1% more tokens
= Δln T 0.00995 ⇒ **0.00050 bpc per 1% step** (dot curve) / **0.00086** (tf curve). These are
secants, i.e. steeper than the endpoint marginal slope, so every bpc number below is an *upper*
bound on what the step saving is worth.

## Proposal 1 — fp16 autocast on the forward/loss path (the step is fp32-GEMM-bound)

**Claim.** Wrapping the step in `torch.autocast("cuda", dtype=torch.float16)` with a
`GradScaler` (the exact pack already in `train/train.py`, `training.precision: "fp16"`) cuts
`sc3g4` from 0.0248 to **0.019…0.021 s/step (−15…−25%)**, worth **+0.008…+0.013 bpc at equal
wall clock**, and at matched tokens it should be bpc-neutral (±0.003).

**Evidence.** (a) The post-MLP is 32.2 of 40.8 GFLOP/step, i.e. 43% of the clock at the measured
fp32 rate. (b) The same T4 measures **2.8 TFLOP/s fp32 vs 21.0 fp16** (DECISIONS 2026-11-21),
and Turing has fp16 tensor cores (DECISIONS 2026-11-15 states this explicitly: "Turing/T4
emulates bf16 but has fp16 tensor cores"). (c) The pack was already measured on this codebase's
GPU path: eager fp16 **+21% tok/s** (4785.9 → 5772.9, same ledger date), with evals left fp32.
(d) The numerically sensitive parts — the prefix cumsum, LayerNorm, softmax, the `[B,T,V]` copy
mixture — are on autocast's fp32 list, so they are untouched.

**How it is measured.** One 360 s session, paired arms with the same seed and data order: `sc3g4`
fp32 (control) and `sc3g4` fp16+scaler. Report `s/step`, `bpc_final`, `bpc_train`, and
`bpc@eqtok` at 25/50/75T MACs. The run is only accepted if the fp16 arm's `bpc@eqtok` is within
0.003 of control; the step delta is read from the same-session pair so host drift cancels.

**Risk to bpc.** Low but not zero: the residual stream and the 5-block stack stay fp32, so this
is GEMM-precision only. Expected +0.000…+0.003 at matched tokens (fp16 mantissa on the head is
the exposed surface; the loss is already fp32 log-probs). No effect on the copy channel's
probabilities, which are computed in fp32.

**Implementation sketch.** Add `precision: "fp16"` to the arm opts (default off) and in
`run()`: `scaler = torch.amp.GradScaler("cuda", enabled=use_fp16)`; wrap forward+loss in
`with torch.autocast("cuda", dtype=torch.float16, enabled=use_fp16):`, then
`scaler.scale(loss).backward(); scaler.unscale_(opt); clip_grad_norm_(...); scaler.step(opt);
scaler.update()`. Keep `val_bpc`/`train_bpc` outside autocast (they are already `@torch.no_grad`
and outside the timed loop for the final read). This is a harness knob, not an arm knob, so the
control is the same code with `enabled=False`.

**Kill criterion.** Kill if the same-session step saving is **<5%** (then the step is not
GEMM-bound and this whole cost model is wrong — re-derive before spending again), or if
`bpc@eqtok` at 50T is worse by **>0.004** (the token gain no longer pays for the precision
loss).

## Proposal 2 — delete the redundant full-vocab passes (copy one-hot, double softmax)

**Claim.** Two `[8192,256]`-class passes carry no information: (i) the copy mixture builds a
dense `one_hot` **int64** tensor and a fp32 cast (25.2 MB) plus 3–4 dense passes, when a
log-space `scatter` needs ~2.5 passes and no one-hot; (ii) `run()` calls
`F.cross_entropy(out["final_log_probs"], y)` on a tensor that is *already* log-normalised, so
`log_softmax` + its backward re-run over `[8192,256]` for a ±1e-7 change in the loss. Together:
**−1.5…−2.5% s/step → +0.0007…+0.0012 bpc**, with `bpc_final` unchanged to 4 dp.

**Evidence.** The current dense path is
`p = log_b.exp(); q = one_hot(cb,V).to(p.dtype); log(((1-g)*p + g*q).clamp_min(1e-9))`. The
copy block as a whole is now ≤3% of the step (0.0248 vs 0.0253 windowed, where the windowed
`[B,T,T]` int64 was 4.3–5.1% — DECISIONS 2026-11-21), and its dominant remaining tensors are
exactly the `[B,T,V]` ones. The double-softmax is visible in `models/iecnn.py`
(`log_y = log_final - logsumexp(...)`) followed by `F.cross_entropy` in `scripts/ab_small.py`
`run()`. The old CPU profile puts `_log_softmax` + `_log_softmax_backward_data` + `max/exp/sub`
at ~12% of named self time — an upper bound, since that arm had a large consensus tensor.

**How it is measured.** Numeric check first (CPU, seconds): assert the log-space rewrite matches
the current mixture's `out["log_b"]` to <1e-6 on a random batch, and that `nll_loss(log_y, y)`
equals `cross_entropy(log_y, y)` to <1e-5. Then one 360 s session with the rewrite behind a model
flag, reporting `s/step` and `bpc_final`; the step delta is the measured pair.

**Risk to bpc.** Effectively zero. Both changes are algebraic identities on already-normalised
log-probs; the only degrees of freedom are fp rounding (FMA order) and the `scatter` write, which
is a single index per row. Expect `bpc_final` identical to 4 dp; any change >0.0002 means a bug,
not a trade.

**Implementation sketch.** In `Region._copy_block` (the `suffix_copy_global` branch) replace
`p/q` with `base = log_b + log1p(-g)`, then
`tgt = logaddexp(base.gather(2, cb[...,None]), log(g))` and
`out["log_b"] = base.scatter(2, cb[...,None], tgt)`. Leave the windowed branches alone for one
week; migrate them only after this arm reproduces. In `run()`: `F.nll_loss(log_y.reshape(-1,V),
y.reshape(-1))` instead of `cross_entropy` (both the train step and the dry pass).

**Kill criterion.** Kill if the measured saving is **<0.5% s/step**, or if `bpc_final` moves by
more than 0.0002 at fixed tokens (a numerical difference that size means the rewrite is not the
identity it is claimed to be).

## Proposal 3 — make the timed budget pay for training, not for eval markers

**Claim.** `MARK_S=30` puts ~30 `val_bpc` calls inside the 900 s budget, and each is 160
**separate B=1 forwards** (`VALW=160`, loop in `val_bpc`), i.e. 4,800 tiny launches against the
compiled B=32 graph — and, because `torch.compile` was traced at B=32, each marker either
recompiles or runs a different graph. Batching the 160 windows into 5 × `[32,256]` forwards
(same windows, same arithmetic) removes the launch amplification: **−0.5…−2% s/step →
+0.0003…+0.0010 bpc**, plus it removes a possible recompile at the first marker.

**Evidence.** `val_bpc` is a Python loop over `w in range(windows)` with `x` of shape
`[1,T]`; `MARK_S` defaults to 30.0 and is compared against wall clock *inside* `run()`'s timed
loop, so marker time is charged to the budget (the code comments already record a five-session
loss when markers ran every step). The model has no active dropout in this arm (`dot_dropout`
defaults to 0.0; `use_messages` is off), so `model.eval()`/`train()` is a guard switch, not a
behaviour change.

**How it is measured.** Instrument `run()` to accumulate `val_bpc` wall time into a separate
counter for one 360 s session (print `t_eval` in RESULT); compare 160×B=1 against 5×B=32 on the
same 160 windows (the bpc must agree to 1e-4). Report both the per-marker cost and the fraction
of the budget it consumes.

**Risk to bpc.** Zero: the windows and the arithmetic are identical; batch independence makes
each window's log-prob unchanged up to GEMM tile order. The only risk is a *reading* risk — if
markers are moved outside the budget without batching, the curve becomes sparse; batching keeps
30 points and shrinks the cost.

**Implementation sketch.** Change `val_bpc` to stack `windows` rows at `VALSTRIDE` spacing into
`[nb,T]` chunks (all windows are contiguous at stride 1 by default) and call the model once per
chunk; keep the per-window `nll_loss` sum. Do **not** change `MARK_S`, so the curve resolution
is preserved and the two protocols are directly comparable.

**Kill criterion.** Kill if measured marker time is **<0.3%** of the budget (then this is below
resolution and should not be run as its own arm), or if the batched bpc differs from the
per-window bpc by >1e-4.

## Rejected while searching

- **TF32 / bf16 for the same GEMMs.** T4 is Turing (sm75): no TF32 tensor cores, and bf16 is
  emulated (DECISIONS 2026-11-15 says so explicitly; CPU bf16 autocast measured 4x *slower*,
  DECISIONS 2026-11-16). On this host only fp16 has a tensor-core path — hence Proposal 1.
- **`mode="reduce-overhead"` / CUDA graphs.** Measured on this exact T4: 2998 tok/s vs 9382 for
  `max-autotune-no-cudnn` (DECISIONS 2026-11-15) — graph replay loses to fused kernels when the
  kernels are large. Also incompatible with the arm's SWA/optimizer tail as written.
- **`max-autotune` compile mode as a separate proposal.** `torch.compile` already buys the dot
  model *nothing* (DECISIONS 2026-11-19) because Inductor's `SplitScan` lowering fails on the
  prefix scan, leaving an eager boundary; the arm already sets `compile: True`. Testing a mode
  change at the same time as fp16 would confound both.
- **Fewer SWA/EMA updates.** Bandwidth math: ~5 MB of params × 4 passes = 20 MB/step = 0.06 ms
  = **0.25%** of the step, and only in the last 55% of steps; `_foreach_*` is one fused kernel,
  so there is no launch win either. Below resolution.
- **Warmup length / grad accumulation / batch shape.** Warmup is 10 steps paid *outside* the
  timed budget (`warm_steps` before `t0`); B=32 is confirmed optimal with throughput flat per
  token at 0.0030 s/1k tokens for B=32/64/128 (DECISIONS 2026-11-19); accumulation cannot change
  bytes touched per token.
- **Smaller cell / head shapes.** Closed as architecture shrinkage; also the only sub-10% rows in
  the table, so even a free win is <2% of the clock.
- **Removing the copy `clamp_min(1e-9)` or the `log`.** The value is needed by the loss; the
  clamp is one pass over 8.4 MB (0.03 ms), far below resolution.

## Probe artifacts

- `scripts/probe_idea_a2.py` — requirements class **model-free / needs-GPU** (uses
  `torch.cuda.Event`; on a CPU host it falls back to `perf_counter` and says the numbers are
  indicative only). It measures, at the arm's exact shapes, the four quantities every price
  above depends on: (1) the 5-block post-MLP stack fwd and fwd+bwd, fp32 vs fp16 autocast, with
  the implied TFLOP/s; (2) one full `[B,T,V]` fwd+bwd elementwise pass (the conversion unit for
  Proposal 2); (3) the current dense copy mixture vs the log-space scatter rewrite; (4) the
  double `log_softmax` vs `nll_loss`. It does **not** by itself split the whole arm — `--full`
  times one real `sc3g4` step fp32 vs fp16, and `--full --profile` prints the op table that
  firms up the rows marked † in the table.
- `python3 -m py_compile scripts/probe_idea_a2.py` — **OK** (checked locally, no torch import
  executed).
- No existing file was modified; no training run was launched.

**Three answers.**

- **Biggest single cost centre:** the **5-block post-MLP head** — 79.0% of the arm's MACs and
  32.2 GFLOP/step fwd+bwd = 43% of the clock at the measured fp32 GEMM rate; the only named
  component that can move the step by >10%.
- **Cheapest change with a predicted s/step:** **fp16 autocast + GradScaler** (already
  implemented in `train/train.py`), predicted 0.0248 → **0.019–0.021 s/step (−15…−25%)**, i.e.
  +0.008…+0.013 bpc at equal clock, for one harness knob and no parameter change; the zero-risk
  cleanup (Proposal 2) adds a further −1.5…−2.5% and should ride in the same session.
- **The one GPU measurement needed to trust this:** a **40-step CUDA-event split of the real
  `sc3g4` step** into post-MLP / cell / head / copy-mixture / optimizer / residual, fp32 vs fp16,
  printed by `probe_idea_a2.py --full --profile` — the analytic table says 43% is in the head,
  but only a per-component timing can confirm the ~26–30% residual and whether fp16 reaches it.
