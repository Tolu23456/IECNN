# Experiment protocol

> **Removal note (2026-12-18):** historical experiments cited below may name shortcut mechanisms that have since been removed from IECNN. Current build guidance is in [`architecture.md`](architecture.md); old configs requesting removed keys fail loudly.

The point of this file is that **a number is only a result if it was produced
under these rules**. The ledgers (`STATUS.md`, `DECISIONS.md`) are only
comparable because every campaign followed them.

## 1. One kernel at a time

Only one GPU kernel runs at a time. It is expensive, and two concurrent jobs in
the same lane are confounded (and Kaggle throttles). Push the next kernel only
after the previous one reports `COMPLETE` **and** its outputs are fetched.

## 2. Fair comparison

Every A/B satisfies all of:

- **Same session.** The control and the arm(s) are trained in the *same* kernel,
  interleaved by arm order, on the same host, with the same harness. Cross-
  session comparisons are confounded by host drift and by the anchor moving.
- **Matched anchor.** Each session re-runs its own reference arm(s). Absolute
  bpc is never compared across sessions; only in-session deltas are claimed.
- **`data_fp` match.** The reported `data_fp` (fingerprint of the exact train
  and val byte ranges) must be identical for both arms. Current canonical value:
  `a23bcd55c7/afc1109404`.
- **Equal wall clock by construction**, and **`bpc@eqtok`** reported alongside.
  A throttled T4 can take 18× longer per step, so wall-clock parity does not
  imply token parity. If any two arms saw different token counts, the honest
  comparison point is the common token floor.
- **Same harness knobs.** `B`, `T`, optimizer, stride, val window, compile
  setting are harness properties, never per-arm.

Reported for every arm: `params`, `s/step` (or `s/1k tok`), `steps`, `tokens`,
`bpc_final`, `bpc_train`, `gap`, `bpc@eqtok`.

## 3. `MARK_S`: never run a claim kernel without it

`MARK_S` is the mid-run validation marker interval (seconds). The emitter takes
it as `mark_s`; the kernel bakes it into `ARM_MARK_S`.

- `MARK_S=0` is only acceptable for a screen. It leaves the session with a
  single endpoint per arm, so **`bpc@eqtok` is unavailable** and arms that
  differ in tokens cannot be resolved.
- For anything that will be written into the ledger, use `MARK_S=450` at a
  900 s budget. That produces two markers per arm and a real interpolation
  floor. The 2×2 (`reports/qpd_2x2_seed0.md`) is the cautionary tale: seed 0 ran
  with `MARK_S=0` and could not resolve `ds128`; seed 1 with `MARK_S=450` could.

## 4. How big a claim has to be

- **Seed noise** in the base at 900 s is ~0.004–0.006 bpc. A difference inside
  that is *not* a result, regardless of sign.
- **Architecture changes** need **≥2 seeds** or a margin well above seed noise.
- **enwik8 frontier claims** need a **900 s confirm** (not 180 s, not 360 s). A
  360 s screen is only for deciding whether to spend the 900 s.
- The val set is a 40,960-byte sample (~0.8% of the 5 MB dev split), so ~0.005
  differences are at the resolution floor. Quote the number, not a p-value.
- **Per-token gains can wash out at equal wall clock.** If an arm is slower per
  step, `bpc@eqtok` can improve while `bpc_final` is flat or worse. Both are
  reported and the ledger says which one the claim rests on.

## 5. The kernel pipeline

Training happens on Kaggle T4 via a generated kernel. The generator is the
protocol — do not hand-write kernels.

```bash
# 1. commit + push first: the kernel clones GitHub main at run time
git push origin HEAD

# 2. emit the kernel dir (tag budget arms seed n_train val_off n_val mark_s gen dir)
python3 scripts/mk_kernel.py kapr900s0 900 \
  "iecnn-...-c,iecnn-...-c-kres8,iecnn-...-c-kres4" \
  0 90000000 90000000 5000000 450 0 /tmp/kapr900s0

# 3. push it
kaggle kernels push -p /tmp/kapr900s0

# 4. watch, then fetch outputs
kaggle kernels status voidmaster000/iecnn-kapr900s0-gpu
kaggle kernels output voidmaster000/iecnn-kapr900s0-gpu -p /tmp/kapr900s0_out
```

The emitted kernel:

1. **clones main into `/tmp/iecnn`** (never `/kaggle/working`, which must stay
   lean or the output listing times out);
2. runs a **pre-flight** (`scripts/preflight.py`) that fails if the checkout
   lacks the mechanism the arm name promises (e.g. `k_residual` /
   `_project_keys`) and if the published dir has too many files;
3. downloads enwik8, slices the canonical 90/5 split, records `data_fp`;
4. runs `ARM_DRY=1` over **every** arm: build, one fwd/bwd, one val pass, the
   pointer audit, optional generation. **The timed run is refused unless every
   arm prints `DRY k/k`.** This is the only runtime check for arms whose torch
   tests cannot run locally;
5. runs the timed arms under a driver-level bound (`run_bounded`) — an arm
   without an internal bound once ran 11.8 h into the session cap;
6. runs `scripts/probe_population.py` on each saved checkpoint, so every dot
   arm reports its drop-one / alone / effective-N / read-geometry numbers at
   its own budget.

Outputs: `results_<tag>.jsonl` (one `RESULT` row per arm + `tag/arms/budget/
exit`), `pop_<tag>.json`, `ckpt/*.pt`, and the log.

### Failure modes to check, not assume

- **`ARM_SLOW_GATE` raises `SystemExit(0)`**, which escapes `except Exception`.
  A throttled host therefore exits **0** with no `RESULT` rows. Always verify
  RESULT rows, never the exit code alone.
- **`DRY k/k` must be `n/n`.** A partial dry pass means the timed run never
  happens; the results file will say `"exit": "preflight"`.
- **The kres arms must print the same step-0 loss as base** (U is zero-init). If
  they don't, the mechanism is not a clean zero-init — stop before spending the
  timed arms.
- **s/step health:** a healthy x5 arm is ~0.027 s/step; 0.33–0.84 is a throttled
  host signature.

## 6. Adding a mechanism — checklist

1. **Flag-gate it** and make flags-off bit-identical. If it has a trained
   factor, zero-init it so step 0 is value-identical to the control.
2. **Append new parameters at the end of `__init__`**, drawn from a private
   generator. Otherwise the extra random draws shift the shared trunk's init and
   the A/B is not fair.
3. **Refuse incompatible combinations** with a `ValueError`, rather than
   silently taking a path where the flag is a no-op (that mislabels the arm).
4. **Wire every read path** the arm can take — window, global prefix, and the
   pointer/probe reproductions in `scripts/ab_small.py:pointer_audit` and
   `scripts/probe_population.py` — or guard the rest off.
5. **Tests:** exact zero-init identity, flags-off identity, param delta, a
   gradient-flow check, and every guard. Torch tests only run on a torch host;
   locally `python3 -m py_compile` + the pure subset (see `RUNBOOK.md`).
6. **Register the arm** in `scripts/ab_small.py` (`ARMS`) and thread the flag
   through `scripts/arm_specs.py`.
7. **Pre-register the falsifier**: what result closes the axis, written down
   *before* the kernel returns.
8. **Emit with `MARK_S=450`**, run the control + the mechanism in one session,
   read `bpc@eqtok`, then write the report and the ledger row.

## 7. Reading a result

1. Confirm `DRY n/n`, no `preflight` exit, and `data_fp` matches.
2. Compare `bpc_final` at equal wall clock **and** `bpc@eqtok`.
3. Compare geometry from `pop_*.json`: `effective_dots`, `dot_dist_back`,
   `distinct_per_pos`, `dot_read_entropy`, `alone_bpc`, `drop_one_delta_bpc`.
   A bpc move without a geometry move often means the mechanism did not take the
   path you think it did.
4. Check the falsifier that was pre-registered. If it fires, **close the axis**
   in `DECISIONS.md` and add it to the do-not-reopen list. Moving on is the
   result.
