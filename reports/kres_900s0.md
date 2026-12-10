# `k_residual`: does a dot get its own key address space?

Kernel `iecnn-kres900s0-gpu`, seed 0, 900 s/arm, `MARK_S=450`, canonical
enwik8 90/5 split, `data_fp a23bcd55c7/afc1109404`, checkout `30f3e6f`,
pre-flight **`DRY 3/3 arms ok`, step-0 loss 5.616 on all three arms** (the
zero-init contract held). No slow-gate abort.

Arms, against the matched `x5-rr2-c` control:

## Result

| arm | params | steps | tokens | s/step | `bpc_final` | Δ wall | `bpc@eqtok` | Δ eqtok | `bpc_train` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| base | 835,376 | 32,554 | 266.68M | 0.0277 | **1.8408** | — | **1.8968** | — | 1.8208 |
| kres8 | 838,832 | 30,648 | 251.07M | 0.0294 | 1.8458 | **+0.0050** | 1.8979 | **+0.0011** | 1.8251 |
| kres4 | 837,104 | 30,707 | 251.55M | 0.0293 | 1.8486 | **+0.0078** | 1.8991 | **+0.0023** | 1.8254 |

`bpc@eqtok` at the common **251.07M** tokens. Param deltas are exactly the
predicted `N·(d·r + d_q·r)`: +3,456 (r=8) and +1,728 (r=4).

**Both arms lose.** Worse at equal wall clock by more than the ~0.004–0.006 seed
noise, and non-positive at equal tokens (a +0.002 nudge is inside the
0.005 resolution floor, but it is not an improvement). The loss is not a
token-deficit artefact: `kres8` is also worse per token.

**The mechanism costs 6% of step time** (0.0277 → 0.0294 s/step) because the
per-dot key read replaces one shared GEMM with a per-dot einsum. So a tie at
equal tokens would still be a real loss at this budget.

## Geometry: the read did not move

In-session pointer audit:

| metric | base | kres8 | kres4 |
|---|---:|---:|---:|
| `distinct_per_pos` | 2.91 | 2.87 | 2.88 |
| `mean_dist_back` | 2.08 | 1.97 | 2.03 |
| `dot_dist_back` | `[4.22, 1.97, 0.07]` | `[3.89, 1.96, 0.08]` | `[4.04, 1.98, 0.07]` |
| `dot_read_entropy` | `[1.536, 1.478, 1.193]` | `[1.494, 1.473, 1.175]` | `[1.525, 1.476, 1.160]` |
| `dot_frac_end` | `[.008, .004, .932]` | `[.008, .004, .925]` | `[.007, .004, .927]` |

Identical, within noise. Dot 2 still ends every read at the window end, dots 0
and 1 still sit at horizons ~4 and ~2, and the committee still uses ~2.9 of 3
dots.

## Weight-space check: did the residual even learn anything?

`scripts/probe_key_geometry.py` (stdlib only, reads the checkpoint directly)
rebuilds each dot's key map `K_n = w_k + U_n V_nᵀ` and measures the
participation ratio of the keys on an isotropic input, plus the PR of the
*between-dot difference*:

| checkpoint | `pr_keys` (of 16) | top-1 frac | `pr_between_dot` (of 3) | ‖U_nV_nᵀ‖/‖w_k‖ per dot |
|---|---:|---:|---:|---:|
| base (shared `w_k`) | 1.605 | 0.779 | **0 (identical by construction)** | — |
| kres8 | 1.674 | 0.760 | **1.358** | 0.142 / 0.027 / 0.021 |
| kres4 | 1.686 | 0.758 | **1.165** | 0.166 / 0.026 / 0.036 |

This matters for interpretation: the arm is **not** a silent no-op. The
residual grew to 14–17% of the shared key norm on dot 0, and the three
residuals are nearly orthogonal (`resid_cos` ≤ 0.14). So the optimiser *did*
use the capacity it was given. What it could not do is **separate the dots'
key spaces**: the aggregate key PR moves 1.61 → 1.67, and the between-dot key
differences span only 1.17–1.36 of a possible 3 directions. The residual is
small relative to `w_k` and, when added, three nearly-parallel key maps still
produce a ~1.6-dimensional address space.

## Pre-registered falsifier: it fires

> kres flat/worse **and** key participation ratio still ~1.5 ⇒ close the read
> axis for good.

- bpc improvement: **−0.0011 / −0.0023** (i.e. it did not pay at either
  comparison point), and +6% step time;
- key PR: **1.61 → 1.67** (of 16), between-dot PR **1.17–1.36 of 3**.

**The read axis is closed.** Three independent ways to make a dot a bigger
function have now all failed at this scale:

| axis | arm | result |
|---|---|---|
| what a dot asks | `query_per_dot` | +0.0136 / +0.0182 wall; +0.0209 eqtok (2 seeds); read collapses to `t−1` |
| how much cell it has | `ds128` | flat-to-worse; cell capacity is not the constraint |
| what a dot can look up | `k_residual` | +0.0050 / +0.0078 wall; +0.0011 / +0.0023 eqtok; PR unchanged |

The dot is, at this scale and on this data, a **lag reader**: a small number of
roughly-parallel directions over a shared window, with a mostly-decorative
committee. Adding axes to the read does not buy a bigger function.

## Consequences

1. **Option A (block-only) is now the whole plan.** The post-pool block is the
   only lever that has repeatedly moved bpc at this scale. Next, in the
   literature-ranked order: SwiGLU at 2/3 width (iso-param/iso-MAC), then a
   signed/abstaining copy gate priced offline before any GPU time.
2. **Do not reopen** `query_per_dot`, `query_from_input`, `ds128`, or
   `k_residual` on single-domain next-byte data. A read mechanism could only
   pay if the training signal changes (multi-task / aspect data), which is out
   of scope here.
3. **The 6% step cost is itself a finding**: any per-dot read loses the shared
   GEMM. Even a mechanism that helped per token would have to beat 6% of step
   time to matter at equal wall clock.

## Caveats

- One seed. A mechanism that is *negative* in seed 0, costs 6% of step time, and
  leaves the geometry flat does not need a second seed to reject; that budget is
  better spent on the block.
- `bpc_final` is SWA-evaluated and `bpc@eqtok` is interpolated from the two live
  markers, so the absolute levels differ (~0.05); only the in-session deltas are
  claimed.
- The base finished this session at 1.8408 (the `qpd` session's base was
  1.8343): ~0.007 of session drift. Cross-session deltas are not used.
