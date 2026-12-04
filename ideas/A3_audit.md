# A3 — adversarial audit of the campaign's claims

2026-11-24. Scope: the new `iecnn-g4-360-gpu` global-index claim (`sc3g4` 1.7200
vs `sc3ev` 1.8045, −0.0845 at 360 s, one seed) first, then C1–C4. All arithmetic
below is from the numbers in `DECISIONS.md` rows 195/199/208/210/211/214/217 and
`STATUS.md`, plus `models/region.py`, `scripts/ab_small.py`,
`scripts/build_copy_index.py`, `scripts/mac_table.py`, `scripts/flops_audit.py`.
No arm was run, no checkpoint was read (none are on this machine).

## Bottom line

1. **No leakage.** The pointer is provably strictly earlier (`build_copy_index.py:54` stable sort + `:59`), the copied byte is at most the last *observed* byte (`:64`), and the val index cannot see a future val byte. The empirical check agrees: copy accuracy is **50.7%**, not 100%. Leakage is not the problem.
2. **The number is probably real and if anything understated** — but the claim "only the pointer's information source changed" is **false**: `sc3g4` vs `sc3ev` bundles three changes, and one of them is a previously confirmed −0.0066 mechanism that `suffix_copy_global` structurally cannot express. The index-only effect is ≈ **−0.089**, not −0.0845.
3. **The single biggest unknown is not leakage, it is provenance:** **98.0% of val pointers land inside the val slice itself and only 0.8% in the prepended 4 MB of train history.** The "whole 90 MB corpus" framing describes train-time behaviour, not what the val number measures.
4. **The transformer anchor is still the weakest link.** `tf-swa-c` is 408k params / 430k MACs; the dot arm is 835k / 830k. Nobody has ever run a *capacity-matched* transformer (d128-L3 ≈ 656k params, **721k MACs/token — cheaper per token than the dot arm**) at any budget.
5. **The campaign's "confirmed" standard is a 1-in-4 sign test.** At n=2, p<0.05 requires the two seed deltas to agree to within `mean/6.35`. No measured mechanism clears that, and no multiple-comparison correction exists anywhere in the ledger.

## Claim-by-claim verdicts

`C0` is the new claim; C1–C4 are the four sentences of `STATUS.md`'s opening
paragraph (the IDs are not written down anywhere in the repo — see *What I could
not check*).

| # | Claim | Verdict | Why |
|---|---|---|---|
| C0 | `sc3g4` beats `sc3ev` by −0.0845 at equal wall clock, "only the pointer's information source changed" | **Screen holds; attribution fails** | −0.0845 is 8.45× the 360 s floor and 1.3× the largest 360 s mechanism ever measured. But the two arms differ in k (4 vs 3), in pointer rule (single most-recent vs max-extension selection over 3 candidates), and in effective copy mass at init (96.9% valid vs 23.3%). Decomposition below gives index-only ≈ −0.0893. |
| C1 | dot ahead of the transformer at equal wall clock by 0.0252 (900 s, two seeds) | **Holds as measured, mislabelled** | The comparison is 835k params + an exact-match retrieval channel vs 408k params with neither. It is a capacity+capability result, not an architecture result. The control that would separate them (tf-d128-L3) has never been run. |
| C2 | ahead at equal tokens by ~0.06 | **Weakest of the four** | At equal tokens the dot arm has already spent 1.93× the MACs, so this is a *stricter* bar, not an equal one — defensible as a robustness check, meaningless as efficiency. The numbers are raw markers (`ab_small.py:2290`), salted against the SWA endpoints used in C1. |
| C3 | ahead at matched total MACs at every budget (25T −0.100 … 150T −0.013) | **Holds; conservative in the dot's favour** | Verified: 829,760 vs 430,080 MACs/token = 1.93×. But per-MAC wall clock is 0.76× tf's (0.0267/0.0182 = 1.47 time for 1.93 MACs), so the table *understates* the dot's efficiency. The decay to −0.013 at 150T is correctly disclosed. |
| C4 | two seeds, both negative, is a confirmation | **Sign test only** | sc3ev pairs −0.0095/−0.0036: mean −0.0066, \|d1−d2\| = 0.0059, t = 0.0066/0.00295 = **2.22, p ≈ 0.27**. A no-effect mechanism passes "both seeds negative" 25% of the time; ~10 mechanisms were promoted, so ~2.5 spurious confirmations are expected. |

## Confounds found

**1. C0 bundles three changes, and the global path cannot express one of them (F9, F11).**
`sc3ev` = `suffix_copy=3, suffix_copy_slope=True, suffix_copy_vote=3` (`ab_small.py:1631`).
`sc3g4` = `suffix_copy=4, suffix_copy_slope=True, suffix_copy_global=True` (`:1661`).
Selection over the three most recent occurrences is *deleted*, not ported: at
`region.py:1292` the global branch returns before the vote branch at `:1313`, and
the index stores only one pointer per position, so selection is not representable
without a different (m-store) index. Decomposing with the ledger's own prices
(k=4 over k=3 = +0.0018 out-of-fold; selection = −0.0066 trained):

```
index-only = −0.0845 + 0.0018 − 0.0066 = −0.0893
```

*Direction:* the reported delta is **conservative by 0.005** (the bundle throws
away the selection gain), but the sentence "only the pointer's information source
changed" is wrong and would not survive a referee who reads the two arm rows.

**2. "Matched tokens −0.0901 beats equal clock −0.0845" is an estimator switch, not a token effect.**
`ab_small.py:2290` records raw-marker `val_bpc`; `:2298` overwrites the weights
with the SWA average and only then computes `final`. `bpc_at` (`:2320`) therefore
returns a **raw** number, while the headline is **SWA**. The gap is exactly the
difference in SWA gain:

```
SWA gain ev = 1.8554 − 1.8045 = 0.0509
SWA gain g4 = 1.7653 − 1.7200 = 0.0453
0.0509 − 0.0453 = 0.0056 = 0.0901 − 0.0845      ✓ exact
```

*Direction:* **overstates** the per-token result by 0.0056 (6.6% of the effect).
Both arms are dot arms with `swa=0.99`, so this is not the tf/dot SWA asymmetry —
it is a raw-vs-SWA mismatch inside a single sentence.

**3. The train/val gap sign is inverted in the row's own narrative.**
`bpc_train` and `bpc_final` are both computed *after* the SWA copy
(`ab_small.py:2298-2301`), and the reported gap is `train − final`:
1.8141 − 1.8045 = +0.0096, 1.7379 − 1.7200 = +0.0179. **Positive means the train
draws are *harder* than val, not that the arm overfits.** The row reads "+0.0179,
so the arm fits train harder" — the opposite of what the arithmetic says. The
real quantity is the val-specific excess:

```
gain on val           = 0.0845
gain on train draws   = 1.7379 − 1.8141 = 0.0762
val-specific excess   = 0.0083  (9.8% of the effect)
```

*Direction:* the stated overfitting worry is **unsupported**; what is supported is
a ≤10% val-flattery bound of 0.0083, and even on fresh training draws the arm
wins by 0.0762.

**4. Nothing in the ledger has ever checked where the pointers come from — this is the one thing nobody checked.**
Measured model-free on a same-protocol replica (local enwik8 39 MB subset; `hist`
= 4 MB; `val` = the next contiguous 5 MB; k=4, exact `build()` rule):

| val positions whose most-recent-earlier 4-gram match lands in | share |
|---|---|
| the val slice's own prefix | **98.01%** |
| the prepended 4 MB of train history | **0.80%** |
| nowhere (sentinel 255) | 1.19% |

and, among val pointers, `P(distance ≤ 256 B) = 17.4%`, `≤ 1 KB 34.0%`,
`≤ 16 KB 76.2%`, `≤ 1 MB 99.4%`. Copy accuracy `P(copy_byte[t] == byte[t+1])`:
50.7% overall, 55.2% in-window, 49.9% out-of-window, 47.3% from train history.

*Direction:* **deflates the "whole 90 MB corpus" framing** — at val the channel is
98% self-retrieval from the evaluation slice. It *does not* deflate the capability
claim, because 83.4% of g4's fires are beyond 256 bytes (using the campaign's own
published coverages, (96.9−23.3)/96.9 = 75.9%), and those marginal fires are right
53.0% of the time:

```
(0.969×0.554 − 0.233×0.630) / (0.969 − 0.233) = 0.3900 / 0.736 = 0.530
```

i.e. the *newly* covered 73.6 points are 21× chance (1/40). The honest sentence is
**"g4 − ev measures the value of information beyond 256 bytes, because ev's window
is 256 bytes"** — that is −0.0845 and it is a capability change (F11), not an
efficiency one.

**5. The index build is outside the timer, but its cache key is not keyed on the data.**
`ab_small.py:1968`: `tag = f"k{k}_cap{GCOPY_CAP}_h{hist}"` — no `data_fp`, no
`N_TRAIN`. `out_dir` defaults to `dirname(TRAIN_PATH)/gcopy`, so every corpus
slice that shares a path and an `N_TRAIN`-compatible length silently reuses the
old tables. A longer index run against a shorter corpus is *harmless* (pointers
look only backwards); a *different* corpus at the same path is not. On the val
side the prepended 4 MB would come from the wrong tail, mispointing 0.8% of
positions.
*Direction:* silent staleness; magnitude 0.8% of val positions in the worst case,
but it is a reproducibility hole in a one-off artefact the claim depends on.

**6. F8's brute-force assertion never runs in the timed path.**
`build()` is called bare at `ab_small.py:1975` and `:1982`; the `--check` path
(`build_copy_index.py:116-127`, `_brute` at `:88`) exists only in `__main__`.
F8 ("asserted against a brute-force reference on at least one position, or a
misalignment will look like a mechanism result") is therefore satisfied only *in
substance*: the frozen-base probe's 55.4% accuracy at 2.5% chance could not come
from a misaligned table. That is strong evidence, but it is not an assertion, and
an off-by-one in `o = GC["hist"] + i` (`:2031`) would produce a large positive
delta that looks exactly like this one.
*Direction:* unquantified exposure to the one failure mode that would fake the result.

**7. The build-cost disclosure has one wrong number and one unstated asymmetry.**
`n=90e6`; outputs are two uint8 arrays per corpus (`build_copy_index.py:15`,
`:128-129`), so on disk `2×90 MB + 2×9 MB = 198 MB ≈ 0.20 GB`, **not the 450 MB
quoted**. Peak RAM is right: `h` uint64 720 MB + stable argsort int64 720 MB +
int32 copy 360 MB + `h[order]` 720 MB + corpus 90 MB ≈ **2.6 GB**. Time 1–2 min is
credible (≈2.4G comparisons for the stable sort + 8 shrinking extension passes).
The build runs at `:2383`, before `t0` at `:2208`, so the 360 s is honest.
*Direction:* the disk figure is **overstated 2.3×** (safe direction, but it is in a
sentence that says this "must be stated with the claim"); the real asymmetry is
that tf pays 0 s and 0 MB for an artefact the dot arm cannot run without, and the
arm is 2 s *faster* per step only *after* that artefact exists.

**8. "Ahead at equal tokens" is not interpolated for the arm that defines the common point.**
`common_tok` is the slowest arm's final count, and `bpc_at` clamps to `pts[-1]`
when `tokens >= pts[-1][0]` (`:2331`). So the defining arm's "eqtok" is its own
last raw marker, up to `MARK_S=30 s` stale, while the other arm is interpolated.
*Direction:* conservative here (the defining arm is the *slower* one, so its stale
point is its best point — biasing its eqtok low, against the dot claim), but the
number is not a like-for-like interpolation and should not be quoted to 4 dp.

**9. Step time includes ~12 marker evaluations, and the MAC table excludes the compare.**
`el` is taken after all marker evals (`:2290`), so `s_per_step` carries ~1.7% of
eval overhead — equal for both arms, so harmless. The MAC table excludes the
`[B,T,T]` compare and 1.5–2.2% of launch-bound step time, which is why g4 is
credited with ev's MACs despite doing strictly less work per step.
*Direction:* both **conservative for g4**; the reported −2.0% step time is
therefore a floor, not a flattered number.

## Minimum falsification suite

Ordered by information per unit compute. Tests 1–2 cost **0 GPU-min** and reuse
artefacts that already exist; tests 3–4 cost 24 GPU-min total. Pre-registered
numbers are chosen to be wrong-able.

**T1 — Index provenance and causality, model-free (0 GPU-min, ~3 CPU-min).**
Build the index on `train[0:90M]`, then on `train[86M:90M] + val[0:5M]`, and
report: (a) count of positions with `src >= t`; (b) `mean(copy_byte[t] == blob[t+1])`;
(c) the landing split (val / hist / none) and the distance CDF; (d) `du -sh` of
the four `.npy` files.
*Pass:* (a) exactly 0; (b) ∈ [0.45, 0.65]; (c) val-landing ≥ 0.95; (d) ≤ 0.25 GB.
*Fail-leak:* (b) > 0.95 — the copy is the label. *Fail-broken:* (b) < 0.10 — off-by-one.
*Fail-attribution:* (c) val-landing < 0.80 — then the 90 MB corpus really is doing the work and my replica is unrepresentative.
This is the test F8 already requires and nobody ran.

**T2 — Four-cell gate ablation on the existing checkpoints (0 GPU-min, ~10 CPU-min).**
`{sc3ev, sc3g4} × {copy on, copy=None}` at the 900 s confirm's saved SWA weights,
160×256 stride 122, same as `iecnn-genablate`. `copy=None` makes
`region.py:1298` skip the channel and return the base `p`.
*Pass "the win is the channel":* for both arms `bpc(off) − bpc(on) ∈ [0.05, 0.20]`
**and** the `ev`-vs-`g4` gap with the channel off is < 0.02.
*Fail "the win is the base model":* that gap > 0.04 — training with an index
improved `p` itself, which is a different (and more interesting) claim than
retrieval, and the row's "same mixture" framing dies.

**T3 — Capacity-matched transformer anchor, one arm (12 GPU-min).**
`tf-d128-L3` in the same session as a fresh `tf-swa-c`: ~656k params (0.79× the
dot arm), 720,896 MACs/token (0.87× — **cheaper per token than the dot arm**),
≈0.028 s/step, so it gets *more* tokens in the same 360 s.
*Pass "the anchor is honest":* `tf-d128-l3 ≥ tf-swa-c + 0.015`, i.e. the 408k
anchor is genuinely the best transformer at this budget.
*Fail "straw man":* `tf-d128-l3 ≤ tf-swa-c` — then C1 is a capacity result and
"suffix index beats the transformer" must be restated as "2× capacity + retrieval
beats 1× capacity".

**T4 — Attribution arm: global index against the *windowed single-pointer* twin (12 GPU-min, 3 arms).**
`tf-swa-c` (anchor) + `sc3e` + `sc3g4` in one 360 s session. This removes the
selection term (`sc3ev`) from the baseline so the delta isolates the index at
fixed pointer rule and k.
*Pass:* `sc3g4 − sc3e ≤ −0.070`, consistent with the −0.0893 decomposition.
*Fail:* `sc3g4 − sc3e > −0.050` — the measured 0.0845 was mostly the arm getting a
*worse* pointer rule and still winning for another reason (gate/throttling/noise).
Cheaper variant if only 6 GPU-min exist: run `sc3g4` against `sc3ev` again at 360 s
with a different seed and require `|d_s0 − d_s1| < 0.0133` (the n=2 p<0.05 bound
for a 0.0845 mean).

**Already-running and not counted:** `iecnn-g4b-900-gpu` (60 GPU-min, 5 arms). Its
pre-registered acceptance should be `g4 − ev ≤ −0.005` on **both** seeds, with the
effect quoted as a range, not a point.

## What I could not check

- **No torch/numpy and no checkpoints or session JSONs locally.** I could not
  recompute `bpc_final`, re-read the marker curves, verify `14259 × 0.0253 = 360.8 s`
  and `14534 × 0.0248 = 360.4 s` from raw rows, or confirm the 55.4%/96.9% figures
  on the campaign's own corpus. Every delta above is derived from quoted numbers.
- **My landing statistics are a replica, not the campaign corpus.** Local
  `data/train.txt` is a 39 MB enwik8 subset (`data_fp` differs from
  `a23bcd55c7`); I used `hist=4 MB` and a contiguous 5 MB val out of the same
  file. The *shape* (98/0.8/1.2, 83% out-of-window, 50.7% accuracy) should
  transfer; the digits will move by a few points on the real slice.
- **`ARM_GCOPY_HIST` is assumed to be 4 MB** (from the code comment at
  `ab_small.py:1944`, tag `h{hist}`, and the row's "4 MB of train history"). If the
  kernel set 8 MB, the val/hist split shifts toward hist but stays dominated by val.
- **I could not see the Kaggle working directory**, so I cannot tell whether
  `gcopy/` was cold-built in that session or reused from an earlier one — which is
  exactly confound 5. The 1–2 min build claim is consistent with `g4` having the
  *most* steps of the two arms only because the build is before `t0`.
- **No GPU timing.** The −2.0% step time is accepted as reported; it is mechanistically
  plausible (two uint8 gathers replace a 256×256 int compare) and is conservative
  in three separate ways (confounds 2, 9).
- **C1–C4 are reconstructed** from `STATUS.md`'s opening paragraph. No file in the
  repo defines the claim IDs, which is itself a problem: an auditor cannot tell
  whether a claim was quietly reworded between sessions.

## Three bullets

- **Most vulnerable claim:** C1/C3's framing, not C0. "The dot model beats the
  transformer" is 835k params + an exact-match retrieval channel against 408k
  params with neither, and the capacity-matched transformer (d128-L3, 656k params,
  **fewer MACs/token than the dot arm**) has never been run. C0 is vulnerable only
  in its *attribution*: the global arm deletes a confirmed −0.0066 selection
  mechanism, so "only the pointer's source changed" is false, and the honest
  index-only effect is ≈ −0.089, not −0.0845.
- **Cheapest settling test:** T1, 0 GPU-min and ~3 CPU-min. One number —
  `P(copy_byte[t] == blob[t+1])` — simultaneously rules out leakage (>0.95),
  misalignment (<0.10) and an unrepresentative replica (0.45–0.65), and it also
  delivers the statistic nobody has: 98.0% of val pointers come from val itself,
  0.8% from the prepended train history, 83% from beyond the transformer's window.
- **What a skeptical reviewer should check first:** `scripts/ab_small.py:1661`
  against `:1631` — the two arm definitions. The row's headline sentence says the
  mixture is identical; the configs say `suffix_copy_vote=3` was traded for
  `suffix_copy_global=True` and k=3 for k=4. Then check `:1968`: the index cache
  key has no `data_fp` in it, so the 0.0845 may not be reproducible from a cold
  cache without proving which corpus the tables came from.
