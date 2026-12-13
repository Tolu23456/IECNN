# `sc3ev` confirm session — 2 seeds, 900 s, canonical 90/5 split

**Ran 2026-12-13.** Kernels `voidmaster000/iecnn-sc3ev-confirm-s0-gpu` and
`-s1-gpu`, both clean `DRY 4/4`, Tesla T4, `torch 2.11.0+cu130`, checkout
`85a41be`. One `data_fp` for all rows: `a23bcd55c7/afc1109404`
(train 90,000,000 B / val 5,000,000 B, stride 122). `K_MARK_S=450`, 900 s per
arm. Checkpoints + full logs retained under `checkpoints/sc3ev-confirm-s0/`
and `-s1/` (gitignored).

Pre-registration: `sandbox/next_session.md` (2026-12-11).

## Results

| seed | arm | params | tokens | s/step | `bpc_final` | `bpc@eqtok` |
|---|---|---|---:|---:|---:|---:|
| 0 | `tf-swa-c` | 408,288 | 408.21 M | 0.0181 | 1.7921 | 1.8799 |
| 0 | `tf-d128-l3-c` | 691,840 | 330.65 M | 0.0223 | **1.6963** | **1.7651** |
| 0 | `x5-rr2-c` (copy shut) | 835,376 | 286.38 M | 0.0258 | 1.8389 | 1.8922 |
| 0 | `x5-rr2-c-sc3ev` | 835,378 | 265.57 M | 0.0278 | 1.7625 | 1.8079 |
| 1 | `tf-swa-c` | 408,288 | 390.82 M | 0.0189 | 1.7896 | 1.8738 |
| 1 | `tf-d128-l3-c` | 691,840 | 314.16 M | 0.0235 | **1.7049** | **1.7692** |
| 1 | `x5-rr2-c` (copy shut) | 835,376 | 285.16 M | 0.0259 | 1.8355 | 1.8885 |
| 1 | `x5-rr2-c-sc3ev` | 835,378 | 264.38 M | 0.0279 | 1.7651 | 1.8091 |

Common-token floor: 265.57 M (seed 0), 264.38 M (seed 1), computed by the
harness. `bpc@eqtok` is the paired equal-token read.

## Paired deltas (negative = first arm better)

| read | seed 0 | seed 1 | rule | verdict |
|---|---:|---:|---|---|
| primary `sc3ev − tf-swa-c` (wall) | **−0.0296** | **−0.0245** | ≥ 0.005 both seeds | **PASS** |
| primary `sc3ev − tf-swa-c` (eqtok) | −0.0720 | −0.0647 | report | confirms |
| control `x5-rr2-c − tf-swa-c` (wall) | **+0.0468** | **+0.0459** | positive, ≥ 0.02 | **PASS** |
| control (eqtok) | +0.0123 | +0.0147 | report | positive but small |
| capacity `sc3ev − tf-d128-l3-c` (wall) | **+0.0662** | **+0.0602** | report | dot **worse** |
| capacity `sc3ev − tf-d128-l3-c` (eqtok) | **+0.0428** | **+0.0399** | report | dot **worse** |
| `tf-d128-l3-c − tf-swa-c` (wall) | −0.0958 | −0.0847 | report | d128 **better** |

## Verdicts against the pre-registration

1. **Primary: PASS.** The windowed 3-gram copy win reproduces on both seeds,
   now against one anchor in one session: −0.0296 / −0.0245. This is the third
   independent session in the same direction (prior: −0.0324/−0.0304 and
   −0.0287/−0.0217). At equal tokens the win is larger, −0.0720 / −0.0647, so it
   is not a tokens-per-second artifact.
2. **Control: PASS.** Copy-shut is +0.0468 / +0.0459 at equal wall clock. The
   session is comparable (`data_fp` identical, same host class, same checkout).
3. **Capacity prediction: FAILED — and this is the load-bearing result.**
   The pre-registration predicted `tf-d128-l3-c` would be *worse* than
   `tf-swa-c` at 900 s because it sees ~20% fewer tokens. It is **better by
   0.0958 / 0.0847** at equal wall clock and by 0.1148 / 0.1046 at equal tokens.
   The dot arm (`835k`, 5 passes, ~266 M tokens) loses to a **691,840-param**
   (`0.83×`) transformer by **0.060–0.066** at equal wall clock **and by
   0.040–0.043 at equal tokens**.

## What this changes

Per the pre-registration, `tf-d128-l3-c` now becomes the honest comparator, and
the claim narrows to **"beats the 408k 1× anchor"**, not "beats the matched
transformer". The windowed copy is a real, reproducible read (it beats both the
anchor and its own copy-shut control), but it does **not** close the gap to a
smaller-capacity transformer at this budget. The earlier "target met" statement
was true only against `tf-swa-c`, which this session shows is an
under-parameterized comparator.

This is not a token-count story: at the common-token floor the dot model is
still 0.040–0.043 behind the 692k transformer, and its per-step cost is 25–27%
higher (0.0278 vs 0.0223 s/step). The remaining gap is capacity/parameter
efficiency of the dot cell, not the copy read and not wall-clock throughput.

## Open decisions (not taken here)

- Add `tf-d128-l4` (884k, 1.06× dot params) as the high-side capacity bound.
  It cannot rescue the dot claim; it only makes the bracket two-sided.
- Re-baseline future mechanisms against `tf-d128-l3-c` (or `tf-d128-l4`) rather
  than `tf-swa-c`, or explicitly keep the 1× claim and say so.
- No new mechanism was added or run; this was a measurement-only session.
