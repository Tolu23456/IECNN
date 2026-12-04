# A5 — Code watch on IECNN (standing investigator)

Rounds 1–4 and the standing summary are complete. Read-only: no code, git, or
GPU changes.

## Round 1 — the moving parts of one step and one eval

All line numbers are current `HEAD` of the files named. The live arms are
`iecnn-n3-x5-p1-ln-decay-d128-w512-rr2-c-sc3ev` and `…-sc3g4`
(`scripts/ab_small.py:1631-1666`). Both are `head_mode="hidden"`, `n_passes=1`,
`n_dots=3`, `d=128, d_s=96, d_q=16, d_v=32, head_post=512×5, reread=2,
global_read=True, spans=(8,)`, so the prob-space path is dead code for them.

### (a) one training step

| # | boundary | file:line | what |
|---|---|---|---|
| 1 | `main()` arm loop | `scripts/ab_small.py:2346-2481` | builds cfg, `_gcopy_for(cfg)`, `build_iecnn`, optional `torch.compile`, calls `run` |
| 2 | `run()` | `scripts/ab_small.py:2179-2331` | AdamW, `batches`, warmup, SWA list, timed loop |
| 3 | `batches()` | `1998-2016` | `x,y` `[B,T]` int64 (via `load`), plus `(byte,ext)` `[B,T]` uint8 only if `GC` |
| 4 | `_fwd()` | `2018-2030` | `model(x, copy=cp)` iff `cp is not None`; this is the crash fix |
| 5 | `IECNN.forward` | `models/iecnn.py:59-108` | `rows = region1_rows(embed(input_ids))` `[B,T,128]`; R=1 so no chain, `log_y = region_outputs[-1]["log_b"]` (`:102`) |
| 6 | `Region.forward` | `models/region.py:1258-1384` | dispatches `_forward_hidden`; then `ngram` (`:1281`), then the copy mixture (`:1285-1383`) |
| 7 | `_forward_hidden` | `region.py:855-1104` | read + dots + hidden pool + `_post` + tied head → `log_b` `[B,T,256]` (`:1051-1052`) |
| 8 | `DotPopulation.forward` | `models/dot.py:789+` | dots produce `state`, `e_state`, `gamma`, `trust_term` |
| 9 | `_post` / `_reread` | `region.py:644-664` / `617-642` | 5× `h += W2 gelu(W1 LN(h))`, reread at sites 0,1 |
| 10 | `_head_logits` | `region.py:666-673` | `h @ emb_table.T`, `[B*T,256]` |
| 11 | copy mixture | `region.py:1285-1383` | `p = log_b.exp()`; mixture written back as `log_b = log(mix)` |
| 12 | loss/backward | `scripts/ab_small.py:2255-2260` | `cross_entropy(final_log_probs, y)`, grad clip 1.0, AdamW step |
| 13 | SWA | `ab_small.py:2263-2278` | `ema = swa*ema + (1-swa)*params` once `frac > 0.45`, swa=0.99 |

### (b) one eval pass (`val_bpc`, `ab_small.py:2032-2054`)

`model.eval()` → for `w in 160`: window `i = w*T*VALSTRIDE` (stride 122) →
`x = val[i:i+T]` `[1,T]` → global arm builds `cp = (va_byte[hist+i : …],
va_ext[…])` `[1,T]` uint8 → `_fwd` → `nll_loss(sum)/n/ln2`. Then `model.train()`.
`VALW=160`, `T=256`, `stride=122`; 160×256 = 40,960 scored positions.

Marks: every `MARK_S` seconds `marks.append([step*B*T, val_bpc(em), step])`
(`ab_small.py:2302-2303`). **Marks use the live weights, not the SWA average.**
At the end (`:2306-2310`) the EMA is copied into the model and `bpc_final =
val_bpc(em)` is measured on the averaged weights. `em` is the uncompiled inner
model even when the arm is compiled (`:2188`, `:2439`), so eval never pays the
compile wrapper.

### where each mechanism lives

- **`copy` enters**: only `IECNN.forward(copy=…)` (`iecnn.py:62,78`) →
  `Region.forward(copy=…)` (`region.py:1263`). It is *ignored* by
  `_forward_hidden`; it is consumed only in the post-head block at
  `region.py:1285-1312`.
- **mixture `(1-g)p + g*q`**: `region.py:1310-1311` (global, one channel) and
  `:1382` (windowed, one channel); multi-channel capped form `:1372-1380`.
  Always in probability space, then re-logged: `log(mix.clamp_min(1e-9))`.
- **gate parameterisation**: scalar `sc_gate` `region.py:209-210`; slope
  `sc_slope` `:218-220`; `logit = a + b*ext` at `:1303-1305` (global),
  `:1323-1327` (vote), `:1349-1351` (single). Extra channels `:1365-1368`.
  Gate is **per region**, not per dot, and multiplies a validity mask.
- **SWA**: `ab_small.py:2201` (init), `2263-2278` (update), `2306-2309`
  (copy back), then `bpc_final = val_bpc` (`2310`). The arm's `swa` is 0.99 in
  every live registry entry; only the `tf-swa-c` family uses 0.995.
- **`sc3ev` vs `sc3g4` difference is one branch**: `region.py:1292`
  (`if self.suffix_copy_global:`). `sc3ev` falls to `:1313-1341` and runs
  `_suffix_vote` (a `[B,T,T]` compare, `:1175-1233`); `sc3g4` takes `:1298-1312`
  and reads two precomputed `[B,T]` arrays. Both use the same gate form and the
  same `q` one-hot/mix code. `sc3g4`'s k is 4 (`suffix_copy=4`), `sc3ev`'s is 3
  (`suffix_copy=3`, `suffix_copy_vote=3`).

## Round 2 — code vs ledger, line by line

**Gate `sigmoid(a + b·ext)` and the clamp.** Code: global `logit =
sc_gate + sc_slope*ext`, with `ext = ce.to(p.dtype).clamp(max=sc_extra_cap) *
valid` (`region.py:1300-1305`); vote `sc_gate + sc_slope*maxext.clamp(max=cap)`
(`:1324-1328`); single `sc_gate + sc_slope*extra.clamp(max=cap)` (`:1349-1351`).
Ledger rows 197/199/212 say “gate = sigmoid(a + b·extension)”. Match, with one
unstated qualifier: the slope sees `min(ext, sc_extra_cap)`, default cap 8, so
it is a slope on the **first eight bytes only**, not on raw extension. The
“84% at ≥8” accuracy table is consistent with a feature that saturates at 8,
but a reader could think the gate distinguishes 8 from 20. No code bug.

**`ext == 255` = no match.** Code: `build_copy_index.build` writes 255 for
invalid (`:69`) and only `e[valid]` for valid (`:84`); the global branch tests
`ce != 255` (`region.py:1299`). Match. Two guards are missing: (a) the
docstring says “CAP < 255 always holds”, but `build()` never asserts it,
`ARM_GCOPY_CAP` is read unvalidated (`ab_small.py:1947`), and the CLI accepts
`--cap 300`; a valid 255 (or a uint8 wrap) is then read as “no match”. (b) The
vote/single paths use `-1`/`0`, not 255; the `Region.forward` docstring scopes
255 to the global channel (`:1263`), so this is consistent, but any code that
assumes one sentinel for all arms is wrong.

**`suffix_copy_vote` rule.** Code: `_suffix_vote` (`:1175-1233`) takes the m
most recent occurrences, computes each candidate’s extension, `maxext =
exv.max`, `keep = valid & (exv == maxext)`, and gives **uniform weight to every
max-extension tie**; the gate sees `maxext`. Ledger rows 198/213 say “selection
by match extension” and “voting among max-extension ties”. Match. One prose
gap: the ledger sometimes says “the follower of the longest-extension
occurrence” (singular), while the code hedges over **all** max-extension ties,
not just the most recent one.

**`suffix_copy_global` indexing.** Code: train index over `N_TRAIN` bytes; val
index over `blob = train[N_TRAIN-hist:N_TRAIN] + va`, `hist =
min(GCOPY_HIST, N_TRAIN)` (`ab_small.py:1973-1982`); `val_bpc` reads
`va_byte[hist+i : hist+i+T]` (`:2044-2047`). The offset is right:
`blob[hist+i+t] = val[i+t]`, so the pointer at model position t is the byte
after the earlier k-gram, and the copied byte is at most the current input.
Match. **Cache-key omission:** `_gcopy_cache` is keyed only by `k`
(`:1959-1961`), and the on-disk tag is `k{k}_cap{cap}_h{hist}`; neither includes
the corpus/`data_fp` or `N_TRAIN`/`N_VAL`. A local rerun after a corpus edit (or
with a different `ARM_NTRAIN`) but the same k/cap/hist silently reuses the old
`.npy` tables: after a corpus edit the wrong bytes are copied, and after
increasing `ARM_NTRAIN` the old table is too short and the gather fails loudly.
The in-process cache key is otherwise harmless because cap/hist are global env
vars.

**`bpc_final` = SWA average.** Code: `ema` from initial params (`:2201`),
updated once `frac > 0.45` with `swa=0.99` (`:2263-2278`), copied back
(`:2306-2309`), `final = val_bpc(em)` (`:2310`). Match. Minor caveat: markers
are appended only when `el >= next_mark` (`:2302-2303`), so the last raw marker
can be up to `MARK_S` (30 s) before the end, and the gap between it and
`bpc_final` mixes EMA averaging with that extra training; the ledger’s “SWA is
0.045–0.061 better” attributes the whole gap to averaging. (Markers evaluate
the live model; `em` is the model itself, `:2188`, not the EMA list `ema`.)

**`bpc@eqtok` interpolation.** Code: `bpc_at` (`:2332-2344`) linearly
interpolates the raw `marks` and returns `None` if `common_tok` is below the
first mark; if `common_tok` is at or above the **last** mark it returns that
last marker’s bpc (`pts[-1][1]`), i.e. it silently clamps rather than
extrapolating. Markers are appended only every `MARK_S` seconds (`:2302-2303`),
so in a wall-clock run the last marker can sit up to 30 s (several million
tokens) before the end. This bites row 217: `common_tok = 116.81M` equals
`sc3ev`’s **total** tokens, so its `bpc_at` call is guaranteed to take the
clamp branch; the last marker is at most 30 s (~9.7M tokens at 0.0253 s/step)
earlier, so `1.8554` is the bpc somewhere in roughly 107–116.8M reported as
116.81M. `sc3g4`’s last marker is likewise somewhere in ~109–119M, so whether
its `1.7653` is interpolated or clamped depends on where the marker fell. The
“matched tokens −0.0901” is therefore not a matched-token difference: at
minimum the `sc3ev` endpoint is an earlier-token value. Two further issues:
(i) the summary prints
`bpc_fin` (SWA) and `bpc@eqtok` (raw markers) in one table, and row 217
compares the **SWA** delta −0.0845 (equal wall clock) with the **raw** delta
−0.0901 (matched tokens) as if they were one protocol; they are not.
(ii) `bpc_at` interpolates between 30 s markers that are already rounded to 4
decimals, so the 4-decimal `bpc@eqtok` is over-precise; `mac_table.bpc_at`
(`:95-103`) at least refuses out-of-range budgets, while `ab_small.bpc_at`
silently returns the endpoint if the range is short.

### Extra: how the three dots differ structurally

The live arm is `n_dots=3`, `n_passes=1`, `share_cell=False`, `pool_first=False`
(so `share_out=False`), `dist_bias=False`, `dynamic_query=False`,
`read_schedule="mix"`, `read_heads=1`, `input_res=False`, `no_lag0=False`.

- **Shared inputs and K/V.** All three dots use the same cell-input recipe
  `[ctx, h_pool, err, round]` (`dot.py:190-203`); at pass 1 `h_pool` and `err`
  are zero (`region.py:951-955`). `self.w_k`/`self.w_v` are single shared
  `nn.Linear(d, d_q/d_v)` (`region.py:429-430`), so the window keys/values are
  identical for every dot. The `ctx` term is the only per-dot input difference,
  and it differs only through the query.
- **Query.** `self.q` is `[p_layers, n_dots, d_q]`, initialised by
  `_orth_cols(d_q=16, n_dots=3)`: QR of a `[16,3]` Gaussian, so the three query
  rows are **orthonormal** (`dot.py:77-83, 230`). This is the one explicit
  force for distinct initial reads.
- **Cell, output, state.** `w_ih_lug`/`b_lug`/`u_lug` are
  `[p_layers, n_cell, …]` with `n_cell = n_dots` when `share_cell=False`
  (`dot.py:399-410`); `p_out` is `[p_layers, n_dots, d_s, d]`
  (`dot.py:420-422`); `s0` is `[p_layers, n_dots, d_s]` at `0.02*randn`
  (`dot.py:396`). Each dot gets an independent random draw.
- **Readout.** `c_w`/`c_b` (gamma) and `g_w`/`g_b` (trust) are per-dot,
  `0.1*randn`/zeros (`dot.py:423-427`).
- **Per-dot but identically initialised.** `g_glob` is per-dot zeros under the
  `mix` schedule (`dot.py:388-394`); `g_decay` is per-dot full 4.6
  (`dot.py:251-256`); `d_bias` is `None` because `dist_bias=False`. These can
  diverge but start equal, so they exert no initial pressure.
- **No diversity loss.** The live arm has `consensus.rho=0.0`,
  `dot_dropout=0.0`, `per_dot_logits=False`; the loss is plain CE on the pooled
  head. Nothing rewards disagreement.

**Verdict:** specialisation is **emergent**, seeded by the orthogonal queries
and the independent cell/output/state draws. Nothing forces a particular dot to
take distance 0 vs 3 vs 6, which is why the role swaps by seed. The one
structural pressure toward a distance-0 dot is that with `n_passes=1` and
`input_res=False` the cell has no direct path from the current token, so one
dot’s distance-0 read is the only way to get it into the pool — exactly the
“input residual” comment at `dot.py:190-203`. That is the near-redundant dot:
it is the input path, not a failed specialist.

## Round 3 — latent siblings of the `copy=None` crash

1. **`A.run` callers never set `A.GC`.** `scripts/acc_report.py:44` and
   `scripts/dot_report.py:89` call `A.run(...)` directly. `run()` does not call
   `_gcopy_for`; only `main()` sets `globals()["GC"]` (`ab_small.py:2363,2396`).
   For `sc3g4`, `GC` stays `None`, `batches()` yields 2-tuples, `_fwd` calls
   `model(x)`, and `Region.forward` takes the `copy is None` branch
   (`region.py:1292-1312`) and returns `out` unchanged. **The arm trains and
   evaluates with the channel off, silently, and the report is labelled as the
   copy arm.** Trigger: `ARM_NAME=…-sc3g4` in either script. Loud vs silent:
   silent, and the bpc looks like a plausible baseline.

2. **`gen_samples` decodes with the channel off.** `ab_small.py:2095` calls
   `generate_bytes(model, …)` without `model_kwargs`; `generate_bytes` re-runs
   the model on the last `ctx` bytes (`models/generate.py:21-54`) and has no
   way to supply the global `(byte, ext)` tables per step. Any generation from
   a global arm is a channel-shut decode. Trigger: `ARM_GEN=1` on `sc3g4`.
   Silent; the samples are reported as the arm’s output. Same for
   `probe_channels.py:203,236` (`model(x)`), which is documented for windowed
   arms but silently drops a global channel.

3. **`suffix_copy_global=True` with `suffix_copy=0`.** `_gcopy_for` checks only
   the raw flag (`ab_small.py:1955`), so it builds the ~450 MB index;
   `Region.__init__` sets `suffix_copy_global = bool(...) and suffix_copy > 0`
   (`region.py:237-238`) and `sc_gate=None` when `suffix_copy=0` (`:208-210`),
   so the forward skips the whole block (`:1285`). **Index built, channel off,
   no error.** Trigger: a config typo. Silent, plus wasted DRY time and RAM.

4. **The “training asserts it is present” comment is false.** `region.py:243-245`
   says a global arm with `copy=None` cannot silently train the baseline because
   training asserts presence; there is no `assert` anywhere on `copy`/`GC` in
   `region.py`, `iecnn.py` or `ab_small.py`. The only guard is `_gcopy_for`
   raising when `GCOPY_HIST <= 0` (`ab_small.py:1956-1957`), which does not fire
   when `GC` is simply never assigned. Trigger: (1) or (2). Silent.

5. **Hash width in the windowed path.** `_suffix_copy`/`_suffix_vote` build
   `h = sum_j x[i-j]*256**j` in int64 (`region.py:1121-1173, 1175-1233`).
   Exact only for `k <= 7`; at `k=8`, `256**8 = 1.8e19 > 2**63-1`, so the hash
   overflows and two different 8-grams can collide, producing a wrong pointer
   with no error. The comment says “exact for k <= 4” (conservative), and
   `build_copy_index` raises for `k>8`, but the model path has no guard.
   Trigger: `suffix_copy>=8` or `suffix_copy_ks` containing 8. Silent; latent
   because the live arms use k=3/4.

6. **`_most_recent_extended` is not the most recent (k+1)-gram.** `sc3ev4`
   derives the k=4 pointer from the `m=3` vote candidates
   (`region.py:1236-1258, 1329-1332`). If the most recent 4-gram match is older
   than the 3rd-most-recent 3-gram match, it is not in the candidate set, so the
   “k=4 opinion” is the best of three, not the true most recent. The docstring
   says “the most recent (k+min_ext)-gram match” without the “among the m
   candidates” caveat. Trigger: `suffix_copy_ext4=True` with
   `suffix_copy_vote=3` (`sc3ev4`). Silent under-coverage; not the live arm.

7. **Protocol defaults are toy-scale.** `ARM_VALSTRIDE` defaults to 1
   (`ab_small.py:43`) while every canonical row uses 122
   (`kaggle_runner90.py:102,118`); `ARM_B/T/NTRAIN/NVAL` default to
   8/64/4M/60k (`:30,34,37,38`) vs 32/256/90M/5M. A local run that forgets the
   env silently evaluates a different val geometry and corpus, and `data_fp`
   (`:1922`) hashes only the bytes, not B/T/stride/valw, so the row can still
   look canonical. Trigger: any non-runner invocation. Silent.

8. **`ARM_SLOW_GATE` defaults to 0 (off)** (`:2162`), so a throttled host
   produces a valid-looking bpc; the runner sets 0.10. The heartbeat prints the
   rate, so it is catchable by eye, but the default is “no gate”. Trigger:
   local/other runner. Silent unless watched.

## Round 4 — arithmetic re-check

**(a) MAC model, dot vs transformer.** `mac_tf` (`flops_audit.py:106-115`)
counts 4d² projections + 2·(T/2)·d causal attention + 8d² MLP + dV head = 430,080 at
d96/L3/T256. `mac_ie` (`:117-165`) for the live shape
(d128/ds96/dq16/dv32/N3/P1/w8/V256/lug/lean/nologit/reread2/global/head_post
512×5) sums to: read 1,152 + wkv 6,144 + cell 75,456 + scalars 576 + e_state
36,864 + head 32,768 + global 192 + post 655,360 + reread 21,248 + logits 0 =
**829,760**. Ratio 1.929×. The counter is symmetric for GEMMs and omits the same
elementwise ops (LN, softmax) on both sides, so the ratio is a fair GEMM ratio.
But it **omits the copy channel entirely**: both `sc3ev` and `sc3g4` get
829,760, even though `sc3ev` pays a `[B,T,T]` compare and `sc3g4` pays two
gathers; the ledger’s 2% step-time difference is invisible to the counter. It
also omits the dot model’s cumsum/scan, which the ledger itself says dominates
wall clock. So “matched MACs” is a normalized compute axis, not a time axis,
and 1.93× is not a speed claim.

**Concrete MAC bug:** the `reread` term is 0.49% low. `mac_ie` uses
`3*d*rr_q + d*rr_v + s*(rr_q+rr_v)` = 21,248, but `_reread` (`region.py:617-642`)
does `q` (d·dq), `k` (d·dq), `v` (d·dv), `o` (d·dv), plus `s·(dq+dv)`:
`2*d*dq + 2*d*dv + s*(dq+dv)` = 12,672 per site, ×2 = 25,344. Correct total
**833,856**, ratio 1.9388×. Every `X5_MACS=829,760` matched-MAC crossing is
therefore 0.49% low for the dot arm.

**(b) Tokens.** `steps × B × T`: sc3ev 14,259×8,192 = 116,809,728 (ledger
116.81M); sc3g4 14,534×8,192 = 119,062,528 (119.06M); tf900 49,410×8,192 =
404,766,720 (404.77M); sc3ev900 275.0M/274.3M and sc3e900 276.0M are consistent
at 8,192 tok/step. No discrepancy.

**(c) 2.00/1.90 crossings.** The ledger’s crossings come from
`mac_table.macs_to` (`:106-115`), which finds the first `ys[i] >= target >=
ys[i+1]` on the **raw 30 s markers** and linearly interpolates. The arithmetic
is consistent with the MAC map (sc3ev 2.00 at 25.2T → 30.4M tokens; tf 2.00 at
46.7T → 108.6M; 46.7/25.2 = 1.85×, as row 210 says). Two problems:
- **Precision.** Markers are 30 s apart; at 0.025–0.027 s/step that is ~9–11M
  tokens, i.e. ~7.5–9T of MACs. `macs_to` reports crossings to 0.1T (row 208:
  2.00 sc3ev 26.1T, x4 25.9T, x3 25.0T, sc3e 27.3T; 1.90 sc3ev 60.0T, sc3e
  65.9T; row 210, a different 900 s session: sc3ev 25.2/26.5T vs tf 46.7T),
  i.e. 75–90× finer than the marker spacing. The extra digits are not
  supported: the crossing uncertainty is set by local curvature and val noise
  (~0.002–0.005 bpc) divided by the slope (~0.002 bpc/T), ~1–2.5T. The row-208
  ordering “x3 25.0T < x4 25.9T < sc3ev 26.1T < sc3e 27.3T” is inside that
  uncertainty; “x3 is best at 2.00” is not resolvable. The 25.2/26.5T and
  26.1T numbers are from different sessions and should not be quoted as one
  measurement. The 1.90 crossing makes the same point louder: row 208 has
  sc3ev 60.0T, row 210 has 57.4/63.3T — a ~10% session/seed spread, about
  100× the 0.1T reporting precision.
- **First crossing only.** `macs_to` does not require the curve to stay below
  the target, so a transient dip would be reported as the compute-to-target.
  The ledger’s curves are smooth enough that this probably did not happen, but
  the function has no guard.
- **“tf never” (row 208)** is true only for that 360 s run’s range (73.3T); the
  900 s tf arm reaches 1.90 at 91.5T (row 210). The prose should say “never
  within 73T”, not “never”.

Row 217’s “matched tokens −0.0901” also inherits the protocol mix from Round 2:
the equal-wall-clock −0.0845 is SWA, the matched-token −0.0901 is raw markers,
so the two deltas are not on the same eval protocol.

## Standing summary

1. **`acc_report.py:44` and `dot_report.py:89` call `A.run` without setting
   `A.GC`.** A global arm (`sc3g4`) therefore trains and evaluates with the copy
   channel silently off; only `main()` sets `GC` (`ab_small.py:2363,2396`).
   This is the most dangerous sibling of the `copy=None` crash because it
   produces a plausible number, not an exception.

2. **The “training asserts it is present” comment is false.** There is no
   `assert` on `copy`/`GC` anywhere in the model or harness
   (`region.py:242-244`). A global arm evaluated without `copy` takes the
   `copy is None` branch and scores the baseline, silently; `gen_samples` and
   `probe_channels.py` do exactly that.

3. **`bpc_final` and `bpc@eqtok` are different protocols, and `bpc@eqtok`
   clamps.** The summary prints SWA `bpc_fin` beside raw-marker `bpc@eqtok`,
   and row 217 compares the SWA delta −0.0845 with the raw delta −0.0901 as if
   they were one protocol. Worse, `bpc_at` returns the last marker when the
   budget exceeds it, so row 217’s `sc3ev` “matched-token” value is its last
   marker (somewhere ≤116.8M, not 116.81M). The 4-decimal value is also
   interpolated from 30 s, 4-decimal markers.

4. **The MAC map is 0.49% low on the dot arm, and the crossing precision is
   not reproducible.** `mac_ie` counts the reread as `3·d·dq + d·dv`, but
   `_reread` has `2·d·dq + 2·d·dv`; the live arm is 833,856 MACs/token, not
   829,760, so every crossing is 0.49% low. The 1.90 crossing also moves from
   60.0T (360 s) to 57.4/63.3T (900 s seeds), ~10%, so the 0.1T digits are
   not a measurement precision.

5. **Dot specialisation is emergent, not forced.** The only explicit pressure
   is the orthonormal query init (`_orth_cols`, `dot.py:77-83,230`); K/V are
   shared (`region.py:429-430`), the per-dot cell/output/state are independent
   random draws, and there is no diversity loss. The distance-0 dot is the
   model’s input residual (`dot.py:190-203`), which is why the “near-redundant”
   role swaps by seed.

Stopped after Round 4. No code changes, no git, no GPU.

## Round 5 — guards, TinyStories ranking, scale hazards

`4a4520c` added +28–39 lines to `ab_small.py`, and `cd84da3` +3 more; these
are pre-`7b04b71` anchors (see the post-round status at the end): `_gcopy_for`
1952, `_ensure_gc` 2005, `batches` 2026, `_fwd` 2046,
`val_bpc` 2060, `gen_samples` 2108, `run` 2220, `marks` 2345, `bpc_at` 2374,
`main` 2388. `models/region.py` gained 6 lines in `7b04b71`; the Rounds 1-4
refs (1121 etc.) are pre-fix, current: `_suffix_copy` 1127, `_suffix_vote`
1181, `_most_recent_extended` 1242, `forward` 1264, raise 1291.

### 5a — the guards

**`_ensure_gc` covers both direct callers.** `build_iecnn` sets
`self.cfg = config` (`models/iecnn.py:30`); `acc_report.py:30` and
`dot_report.py:53` do `import scripts.ab_small as A`, and call `A.run`
(`acc_report.py:44`, `dot_report.py:89`), so `run`'s `_ensure_gc(model)`
(`ab_small.py:2234`) reads `model.cfg`. `_gcopy_for` resolves the module
globals `GCOPY_HIST` 1946, `N_TRAIN` 1974, `TRAIN_PATH` 1981, `VAL_PATH`/`N_VAL`
1987; `A.run.__globals__ is A.__dict__`, so the caller's `A.TRAIN_PATH` is the
same object. The build is before `t0` (`:2263`), outside the timed budget.
**Residual:** `_ensure_gc` returns a non-None `GC` without checking the new
model (`:2015-2016`), so a direct multi-arm caller that runs a global arm then
a transformer keeps `GC`, `batches()` yields 3-tuples, and `_fwd` passes `copy`
to the transformer → the old `TypeError`. `main()` resets `GC` per arm
(`:2402`, `:2435`); `run()` alone does not. Fix: reset `GC = None` when the cfg
is missing/non-global.

**The `Region` raise is train-only and sees the coerced flag.**
`training = self.training` is resolved at `region.py:1278-1279`, before the
raise at `:1291-1299`; `probe_channels.load_model` calls `model.eval()`
(`:192`), so probes and `generate_bytes` skip it, while a fresh model (train
mode) raises on `copy=None`. But `__init__` stores
`suffix_copy_global = bool(...) and suffix_copy > 0` (`:237-238`), so
`suffix_copy=0, suffix_copy_global=True` is silently the baseline: `_ensure_gc`
checks `copy>0` and does not build, the forward guard sees `False`, and
`main`'s direct `_gcopy_for(cfg)` (`:2435`) builds a k=0 all-255 table. It
should raise at build time: add `if m.get("suffix_copy_global") and
self.suffix_copy <= 0: raise ValueError(...)`.

**`gen_samples` no longer raises at HEAD.** `4a4520c` added a raise; `run`
caught it at `:2366-2368` into `row["gen"]["error"]`, printed `GEN FAIL`, and
the arm still returned — but the error is only in the RESULT JSON/log, not the
SUMMARY table (`:2504-2516`). **HEAD is `cd84da3`**, which removed the raise and
added `OnlineCopyIndex` (`models/generate.py:20-98`); `gen_samples` now seeds
it with `GC["hist"]` train bytes and decodes (`ab_small.py:2122-2137`). So the
"refuses to generate" property is gone; the training-raise test
(`tests/test_lite.py:2267`) still covers the separate Region guard, and
`cd84da3` added the online-index test (`:2343`), but nothing tests the removed
`gen_samples` raise. Two residuals: `gen_samples` reads the
whole `N_TRAIN` with `np.fromfile(..., count=N_TRAIN)` (`:2131`) to take the
last `hist` bytes (use `count=hist, offset=N_TRAIN-hist`), and the online cap is
`suffix_copy_extra_cap` (8), not `ARM_GCOPY_CAP`; they agree by default and the
gate clamps at 8, so only non-default caps diverge.

**The cap guard is partial.** `_gcopy_for` raises for `GCOPY_CAP >= 255`
(`:1959-1965`), and `OnlineCopyIndex` validates `0 < cap < 255`
(`models/generate.py:40-41`). But `build_copy_index.build(raw, k, cap=CAP)`
(`:47`) and its CLI `--cap` (`:115`, used at `:121`) do not; a `cap=300` table
is still writable/loadable. Fix: `if cap >= 255: raise SystemExit(...)` in
`build()`. `suffix_copy_extra_cap` (`region.py:221`) is the gate clamp, not the
sentinel.

**Correction to Round 2.** The commit's note is right: with `BUDGET` a multiple
of `MARK_S=30`, the step that crosses the budget runs before the top-of-loop
break, and its bottom-of-loop marker is appended at the final step, so
`bpc_at(common_tok)` for the slowest arm returns its last marker, not a clamp.
The clamp survives only for `ARM_TOKENS` (break at the top on `tok >= TOKENS`)
and budgets not a multiple of `MARK_S`. Fix: append a final raw marker before
the EMA copy (`:2350`), or return `None` above the last mark.

**Verdict (pre-`7b04b71`):** `_ensure_gc` and the Region raise work for the two
scripts; the gen guard was superseded; the cap guard covers two of four entry
points; the mark-alignment correction is right.

### 5b — ranking the still-open findings

| finding | rank | minimal fix |
|---|---|---|
| gcopy cache key omits `data_fp`/`N_TRAIN`/`N_VAL` (`ab_small.py:1975`) | **(a)** if `GCOPY_DIR` is reused across corpora; (b) otherwise | add `DATA_FP` and the split sizes to `tag` |
| `load` int64 + `build` peak + output tables | **(a)** on a 16 GB T4 | uint8 `load`, cast per batch; chunk/bound the build (5c) |
| 90/5 constants and enwik-only runner (`kaggle_runner90.py:52-54,76-86`) | **(a)** | derive the split from the file size |
| k=8 hash overflow (`region.py:1127-1239`) | (b) only if k≥8 | guard `k>7`; int64 is exact for k≤7, at k=8 only when the oldest byte is ≤127, while `build_copy_index` uses uint64 — the two can disagree |
| `_most_recent_extended` overclaim (`region.py:1242-1262`; comment `:1344-1345`) | (b) if `sc3ev4` is used, else (c) | fix the comment, or scan for the true most recent 4-gram |
| toy defaults + `data_fp` has no protocol (`ab_small.py:30-43,1922`) | (b) local | dynamic `VALSTRIDE`; add `proto` to the row; loud TOY banner |
| `ARM_SLOW_GATE` default 0 (`:2200`) | (b) local, (c) runner | default 0.10 on CUDA, or warn when unset |
| `bpc@eqtok` clamp / SWA-vs-raw mix (`:2374-2386`) | (c) for 900/30; (b) token-budgeted | final raw marker; report SWA and raw separately |
| `build`/CLI cap unvalidated (`build_copy_index.py:47,115`) | (b) | `raise` for `cap >= 255` in `build()` |
| `_ensure_gc` sticky `GC` / coerced-off config (`ab_small.py:2005`) | (b) | reset `GC` per cfg; raise on global+copy=0 |
| `mac_ie` reread 0.49% low (`flops_audit.py:133-134`) | (c) | `2*d*rr_q + 2*d*rr_v + s*(rr_q+rr_v)` |
| 0.1T crossing precision / 10% session spread | (c) | report seed/session CI, not 0.1T |

### 5c — TinyStories-specific hazards

**Memory.** The current 90/5 loads 95 MB and is fine; scaling `N_TRAIN` to the
corpus is what OOMs. `load` reads `n` bytes then `.long()`
(`ab_small.py:1887-1889`), 8×: 1.805 GB train = 14.4 GB int64, 95 MB val =
0.76 GB, ~17 GB peak with the raw bytes; `_fingerprint` also reads `n` bytes
(`:1903`), +1.8 GB. `build_copy_index.build` holds `b` 1n + `h` 8n + `order` 4n
+ `hs` 8n + `src` 4n = 25 bytes/position, plus ~5–25 in bool/int64 temporaries
= **30–50 bytes/position → 54–90 GB at 1.805 GB**; the two output tables are
2 bytes/position = 3.6 GB resident. A T4 has ~16 GB. Fix: uint8 `load` + cast
per batch; stream the md5; build the index on a high-RAM host / in chunks /
on a bounded prefix.

**Split.** `kaggle_runner90.py:52-54` hard-codes 90M/90M/5M and `:76-86`
downloads enwik8. On 1.9 GB that uses 95 MB (5.0%) and leaves 1.805 GB unused;
`VAL_OFF=90M` puts val inside the corpus, not at the tail (disjoint, so no
leakage, but the "last 5 MB" guarantee is gone). The harness trusts
`ARM_NTRAIN`/`ARM_NVAL`: a short file makes `span = train.numel() - T - 1`
negative (`batches`, `:2030`), `hist = min(GCOPY_HIST, N_TRAIN)` can exceed the
real length, and `blob = train[N_TRAIN-hist:N_TRAIN]` is short while `val_bpc`
offsets by `hist` (`:2070-2073`) → IndexError/wrong copies. Fix: set
`N_TRAIN, N_VAL = train.numel(), val.numel()` after `load` (or assert), and
derive the split from the file size.

**`data_fp`.** `DATA_FP` hashes only the first `N_TRAIN` train and `N_VAL` val
bytes (`ab_small.py:1922`): 4.7% of a 1.9 GB file at 90M, and it omits
`B/T/VALW/VALSTRIDE/GCOPY_HIST/GCOPY_CAP/k`. Two shards sharing the first 90 MB,
or two protocols on one shard, collide. Fix: stream the whole file (or
size+head/tail) and add a `proto` dict to the row.

**Val geometry.** `val_bpc` scores `VALW×T = 40,960` positions. A 5 MB val has
stride 122 (0.82% coverage); a 95 MB val has stride 2,319 (0.043%). At ~2.1 M
stories / 1.9 GB (~900 B/story), a 256 B window crosses a boundary ~28% of the
time (~45/160), and the first bytes of a story are high-loss, inflating bpc by
~0.001–0.01. Fix: align windows to the `<|endoftext|>` separator (or reset at
it), exclude boundary-crossing windows, and report coverage.

**Gate calibration.** `sc_extra_cap=8` (`region.py:221`) and the 46/55/63/71/84%
accuracy-by-extension table are enwik8 numbers. TinyStories' small vocabulary
raises n-gram coverage and match length; ext may saturate at 8. Measure the ext
histogram on a TinyStories sample, set `GCOPY_CAP`/`suffix_copy_extra_cap` to
its 90th percentile (≤254), and re-fit the gate before quoting a gain.

**Post-round status (`7b04b71`, `8ce0d9d`).** The residuals in 5a were fixed:
`_ensure_gc` now always resolves from the model's cfg and sets `GC = None` for
a non-global arm; `Region.__init__` raises for `suffix_copy_global=True,
suffix_copy=0`; `gen_samples` reads only `hist` bytes
(`np.fromfile(..., count=hist, offset=N_TRAIN-hist)`); the online cap comes
from the bundle's new `"cap"` key; `build_copy_index.build` rejects `k` outside
1..8 and `cap` outside 1..254; and `run` appends a final raw marker at the true
token total, so the `bpc_at` clamp is fixed for token-budgeted runs too. Post-fix
anchors: `_ensure_gc` 2005, `batches` 2030, `_fwd` 2050, `val_bpc` 2064,
`gen_samples` 2112, `run` 2229, `marks` 2354/2361, `bpc_at` 2389, `main` 2403;
`build` 47; `region.py` 1127/1181/1242/1264/1291. Still open: the gcopy cache
key, the 90/5 split and memory (5c), the k=8 int64 hash (the `build` guard now
rejects k>8, but k=8 still overflows int64 in the model), `_most_recent_extended`,
toy defaults, `ARM_SLOW_GATE`, `data_fp`, val geometry, and the SWA-vs-raw
protocol mix. `8ce0d9d` committed the A1-A5 docs and probes.

Read-only through Round 5. No code, git, or GPU changes by the auditor.
