# `query_per_dot` 2x2 — seed 0 (900 s/arm, enwik8 90/5)

Kernel `voidmaster000/iecnn-qpd900s0-gpu`, seed 0, canonical split
`train [0,90M)` / `val [90M,95M)`, `data_fp a23bcd55c7/afc1109404`, matched
in-session control `x5-rr2-c`. Clean run: `DRY 4/4 arms ok`, no slow-gate
abort, four RESULT rows, `bpc_train`/val gap ~0.02.

## Equal wall clock (900 s/arm)

| arm | params | steps | tokens | s/step | bpc_final | Δ vs base | distinct | dot_dist_back | dot_read_entropy |
|---|---:|---:|---:|---:|---:|---:|---:|---|---|
| base | 835,376 | 32,502 | 266.3M | 0.0277 | **1.8426** | — | 2.90 | [4.33, 1.97, 0.07] | [1.554, 1.480, 1.183] |
| qpd | 841,520 | 31,643 | 259.2M | 0.0284 | 1.8562 | **+0.0136** | 2.43 | [1.11, 1.26, 0.23] | [1.164, 1.253, 0.749] |
| ds128 | 901,072 | 31,208 | 255.7M | 0.0288 | 1.8441 | +0.0015 | 2.82 | [3.72, 1.89, 0.08] | [1.530, 1.480, 1.202] |
| ds128-qpd | 907,216 | 30,576 | 250.5M | 0.0294 | 1.8478 | +0.0052 | 2.44 | [1.20, 0.14, 1.50] | [1.207, 0.510, 1.138] |

Param deltas are exact: `qpd` and `ds128-qpd` each add `128*3*16 = 6,144`;
`ds128` adds 65,696 (`d_s` 96 -> 128).

## Token confound (this session cannot resolve it)

`MARK_S=0`, so `curve=[]` and the summary's `bpc@eqtok` column is empty. The
arms ran **different token counts at equal wall clock**:

* `qpd` 2.64% fewer tokens than base;
* `ds128` 3.98% fewer;
* `ds128-qpd` 5.93% fewer.

So `bpc_final` is *not* an equal-token comparison. A few-percent token deficit
is worth roughly 0.002-0.004 bpc on this shallow part of the curve, i.e.:

* `qpd` (+0.0136) survives the correction at ~+0.009..+0.011 -- **worse than
  base beyond the 0.004-0.006 seed-noise floor**.
* `ds128` (+0.0015) and `ds128-qpd` (+0.0052) are **within one correction of
  base** -- unresolved. They may be slightly better or slightly worse at equal
  tokens.

Seed 1 is the same four arms with `MARK_S=450`, which yields a real
`bpc@eqtok` at the 250.48M-token floor and a second seed.

## Geometry — the decisive part

The 2x2 was built on the claim that a dot reads effectively one slot because
its query is a constant, and that a content query would let it ask a richer
question. The read did change -- so the dot is **not** rigidly one lag -- but
it changed the wrong way:

* `distinct_per_pos` (how many distinct window offsets the committee actually
  uses) fell from 2.90 to 2.43 under `qpd`.
* `dot_dist_back` collapsed from horizons `{0, 2, 4.3}` to `{1.1, 1.3, 0.2}`:
  every dot moved toward `t-1`.
* Per-dot read entropy fell in two of three dots (1.55/1.48/1.18 ->
  1.16/1.25/0.75).

So the per-dot content query is *used* (geometry moves, `w_qi` gets gradient),
but it pulls all three dots onto the same recency prior and **erases** the
horizon structure instead of enriching it. The static query was not the thing
pinning the dots to lags; removing the horizon structure costs bpc.

`ds128` (cell capacity 96 -> 128, +65.7k params) leaves geometry essentially
untouched and buys nothing. Cell size is not the constraint.

## Reading against the pre-registration

`DECISIONS.md` 2026-12-10 falsifier: *if `qpd` is flat/worse **and** geometry
is unchanged, a content query cannot grow a dot.* The conjunction did not fire
as written -- geometry moved -- but the result is stronger and cleaner than
"unchanged":

1. `qpd` is worse beyond seed noise (pending seed-1 eqtok), **and**
2. the geometry moved **toward homogenisation**, not toward richer reads.

Therefore the *query* axis is exhausted: a dot can be re-asked, but a
content-dependent, per-dot question is not a bigger function on single-domain
next-byte data -- it collapses the committee. Combined with `ds128` (capacity
does nothing), neither the dot's question nor its cell size is the lever.

This does **not** close the read axis on its own. All three dots still share
`w_k`/`w_v`, so they only ever differed in *what they ask*, never in *what they
look up* (address space `~1.55`-dimensional of 16). That cell was tested next as
`k_residual` — **and it also lost** (`reports/kres_900s0.md`: +0.0050/+0.0078 at
equal wall clock, +0.0011/+0.0023 at equal tokens, key PR 1.61 → 1.67 of 16).
With that, the read axis is closed.

## Caveats

* One seed. Seed 1 in flight.
* 40,960-byte val sample (~0.8% of the 5 MB split); paired, but ~0.005
  differences are at the resolution floor.
* `alone_bpc` per arm was not re-probed (the fetched probe ran the base
  checkpoint only); per-arm geometry above is the in-RESULT pointer audit.

---

# Seed 1 (`MARK_S=450`) and the two-seed verdict

Kernel `iecnn-qpd900s1-gpu`, same four arms, same split (`data_fp
a23bcd55c7/afc1109404`), clean `DRY 4/4`, no slow-gate abort. With two
markers per arm the summary now reports `bpc@eqtok` at the common
**267.22M-token** floor -- the token-confound fix.

| arm | s0 wall Δ | s1 wall Δ | s1 `bpc@eqtok` | Δ eqtok | s0 distinct | s1 distinct |
|---|---:|---:|---:|---:|---:|---:|
| base | — | — | 1.8871 | — | 2.90 | 2.81 |
| qpd | +0.0136 | +0.0182 | 1.9080 | **+0.0209** | 2.43 | 2.31 |
| ds128 | +0.0015 | +0.0131 | 1.8974 | +0.0103 | 2.82 | 2.89 |
| ds128-qpd | +0.0052 | +0.0079 | 1.8889 | +0.0018 | 2.44 | 2.22 |

Seed-1 absolute finals: base 1.8343, qpd 1.8525, ds128 1.8474,
ds128-qpd 1.8422. Seed spread in the base is ~0.008.

## Verdict

* **`qpd` is a reproducible loss.** Worse in both seeds at equal wall clock
  (+0.0136 / +0.0182) and worse at equal tokens (+0.0209), with the same
  geometry collapse in both seeds (`distinct_per_pos` 2.90/2.81 ->
  2.43/2.31; `dot_dist_back` pinned to ~`t-1`). The token confound did not
  rescue it -- it is worse per token, not merely token-starved.
* **`ds128` is not a win.** Flat in seed 0, +0.0103 at equal tokens in
  seed 1. Widening the cell buys nothing and slightly costs at equal tokens.
* **`ds128-qpd` is a tie at equal tokens** (+0.0018): more cell capacity
  does not rescue the content query.
* No arm beats the matched base. The query axis is exhausted, and cell
  capacity is not the constraint.

The remaining untested "grow the dot" axis was the shared address space:
every dot still projects keys through one `w_k`, so the key space stays
~1.55-dimensional of 16 and three queries can only differ by scalar
direction. That is exactly the measured collapse, and it was the cell the
`k_residual` arm (`-kres8`, `-kres4`) tested.

**Update (same day): `k_residual` lost too** — see `reports/kres_900s0.md`.
+0.0050 / +0.0078 bpc at equal wall clock, +0.0011 / +0.0023 at equal tokens,
at +6% step time, and the key participation ratio stayed 1.605 → 1.674/1.686 of
16. The read axis is closed.
