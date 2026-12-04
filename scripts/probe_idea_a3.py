"""A3 probe: where does a global suffix-copy pointer actually point?

Model-free. Reads a byte corpus, rebuilds the EXACT pointer rule of
`scripts/build_copy_index.py` (most recent earlier occurrence of the k-gram
ending at t), and reports the statistics the campaign has never measured:

  * the faithfulness check, BEFORE any delta: pointers strictly earlier,
    copied byte at most the last observed byte, brute-force agreement with the
    production `build()`;
  * the landing split -- does a val pointer come from the val slice's own
    prefix, from the prepended train history, or from nowhere;
  * the distance CDF, i.e. how much of the retrieval is inside a 256-byte
    window (the transformer's receptive field);
  * copy accuracy `P(copy_byte[t] == byte[t+1])` overall and by region.

The accuracy number is the leak detector with one function:
  ~1.00 => the copied byte IS the label (leak)
  ~0.50 => causal, informative
  ~0.02 => off-by-one misalignment

Statistics are reported twice: over every position of the val slice, and over
only the positions `val_bpc` actually scores (160 windows of 256 bytes, stride
122 -- `i = w*256*122` in `ab_small.py`).

Usage (no numpy needed):
  PYTHONPATH=. python3 scripts/probe_idea_a3.py
  PYTHONPATH=. python3 scripts/probe_idea_a3.py --train data/train.txt \
      --val data/val.txt --hist 4000000 --k 4 --n 5000000 --valstride 122

With numpy available it also cross-checks 20k positions against the production
`build()` so the probe cannot silently disagree with the harness.
"""
from __future__ import annotations

import argparse
import os
import sys

# Pre-registered bands (A3 minimum falsification suite, T1).
ACC_PASS = (0.45, 0.65)
ACC_LEAK = 0.95
ACC_BROKEN = 0.10
VAL_LANDING_PASS = 0.95
VAL_LANDING_ATTR = 0.80


def read_tail(path: str, count: int) -> bytes:
    """Last `count` bytes of a file, or the whole file if shorter."""
    with open(path, "rb") as f:
        return f.read().__getitem__(-count if count > 0 else 0)


def pointer_scan(blob: bytes, k: int):
    """Yield (t, s) for every position with a full k-gram.

    `s` is the most recent earlier position whose k-gram ending at s equals the
    one ending at t, or -1. Same rule as `build_copy_index.py`: a stable sort of
    the k-gram hashes, paired with its predecessor in each equal-hash run.
    """
    last: dict[int, int] = {}
    mask = (1 << (8 * k)) - 1
    key = 0
    for j in range(k - 1):
        key = (key << 8) | blob[j]
    for t in range(k - 1, len(blob)):
        key = ((key << 8) | blob[t]) & mask
        s = last.get(key, -1)
        yield t, s
        last[key] = t


def new_stats():
    return {"land": {"hist": 0, "val": 0, "none": 0},
            "hit": {k: 0 for k in ("all", "win", "out", "hist", "val")},
            "cnt": {k: 0 for k in ("all", "win", "out", "hist", "val")},
            "dists": []}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", default="data/train.txt")
    ap.add_argument("--val", default="data/val.txt")
    ap.add_argument("--hist", type=int, default=4_000_000,
                    help="train bytes prepended to the val index (ARM_GCOPY_HIST)")
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--n", type=int, default=5_000_000,
                    help="val bytes to score (N_VAL)")
    ap.add_argument("--valstride", type=int, default=122,
                    help="ARM_VALSTRIDE; scored positions are w*256*stride+u")
    ap.add_argument("--valw", type=int, default=160,
                    help="ARM_VALW: number of 256-byte val windows")
    args = ap.parse_args()

    try:
        tail = read_tail(args.train, args.hist)
        with open(args.val, "rb") as f:
            val = f.read(args.n)
    except OSError as e:
        print(f"cannot read corpus: {e}", file=sys.stderr)
        return 2
    if not tail or not val:
        print("empty corpus slice", file=sys.stderr)
        return 2
    hist = len(tail)
    blob = tail + val
    n = len(blob)
    step = 256 * max(args.valstride, 1)
    print(f"blob {n} bytes  (hist {hist} + val {len(val)})  k={args.k}"
          f"  scored windows {args.valw}x256 stride {args.valstride}")

    # ------------------------------------------------------------------
    # 1. FAITHFULNESS FIRST -- nothing below is printed until this passes.
    # ------------------------------------------------------------------
    bad_causal = 0
    checked = 0
    for t, s in pointer_scan(blob, args.k):
        if s >= 0:
            checked += 1
            if not (s < t) or not (s + 1 <= t):
                bad_causal += 1
        if t > hist + 100_000:
            break
    print(f"faithfulness: {checked} pointers checked, "
          f"{bad_causal} not strictly causal")
    if bad_causal:
        print("FAITHFULNESS FAIL -- pointer reaches the target, do not read deltas")
        return 1

    try:
        import numpy as np
        from scripts.build_copy_index import build
        m = min(20_000, n)
        cb, _ext = build(np.frombuffer(blob[:m], dtype=np.uint8), args.k, 8)
        agree = tot = 0
        for t, s in pointer_scan(blob[:m], args.k):
            if s >= 0:
                tot += 1
                agree += int(int(cb[t]) == blob[s + 1])
        frac = agree / max(tot, 1)
        print(f"faithfulness: production build() agrees on {agree}/{tot} "
              f"({100 * frac:.2f}%) of the first {m} bytes")
        if frac <= 0.999:
            print("FAITHFULNESS FAIL -- probe disagrees with the production index")
            return 1
    except ImportError:
        print("faithfulness: numpy absent -- production cross-check skipped")
    except Exception as e:  # noqa: BLE001 - diagnostic only
        print(f"faithfulness: production cross-check failed ({type(e).__name__}: {e})")
        return 1
    print("faithfulness OK\n")

    # ------------------------------------------------------------------
    # 2. Deltas.
    # ------------------------------------------------------------------
    allst, smpst = new_stats(), new_stats()
    cut = len(blob) - 1          # last position that still has a target byte
    for t, s in pointer_scan(blob, args.k):
        if t < hist or t >= cut:
            continue
        u = t - hist
        w, off = divmod(u, step)
        sampled = off < 256 and w < args.valw
        for st in (allst, smpst) if sampled else (allst,):
            if s < 0:
                st["land"]["none"] += 1
                continue
            region = "hist" if s < hist else "val"
            st["land"][region] += 1
            if region == "val":
                st["dists"].append(t - s)
            d = t - s
            good = int(blob[s + 1] == blob[t + 1])
            for key in ("all", "win" if d <= 256 else "out", region):
                st["hit"][key] += good
                st["cnt"][key] += 1

    def report(title, st):
        tot = sum(st["land"].values())
        print(title)
        for key in ("val", "hist", "none"):
            print(f"  landing {key:5s} {st['land'][key]:9d}  "
                  f"{100 * st['land'][key] / max(tot, 1):6.2f}%")
        for key in ("all", "win", "out", "hist", "val"):
            if st["cnt"][key]:
                print(f"  acc {key:5s} n={st['cnt'][key]:9d}  "
                      f"{100 * st['hit'][key] / st['cnt'][key]:6.2f}%")
        if st["cnt"]["all"]:
            ws = 100 * st["cnt"]["win"] / st["cnt"]["all"]
            print(f"  in-window <=256B share of fires {ws:6.2f}%   "
                  f"out-of-window {100 - ws:6.2f}%")
        ds = sorted(st["dists"])
        if ds:
            cdf = "  ".join(f"{thr}:{100 * sum(1 for d in ds if d <= thr) / len(ds):.1f}%"
                            for thr in (256, 4096, 65536, 1 << 20))
            print(f"  distance CDF (val->val)  {cdf}")
        print()

    report("ALL val positions", allst)
    report(f"SCORED windows ({args.valw})", smpst)

    # ------------------------------------------------------------------
    # 3. Verdicts, against the numbers A3 pre-registered.
    # ------------------------------------------------------------------
    st = smpst if smpst["cnt"]["all"] else allst
    acc = st["hit"]["all"] / st["cnt"]["all"] if st["cnt"]["all"] else 0.0
    tot = sum(st["land"].values())
    vl = st["land"]["val"] / max(tot, 1)
    ah = st["land"]["hist"] / max(tot, 1)
    print("T1 verdicts (scored windows)")
    acc_v = ("PASS" if ACC_PASS[0] <= acc <= ACC_PASS[1] else
             "FAIL-LEAK (copy is the label)" if acc > ACC_LEAK else
             "FAIL-BROKEN (off-by-one)" if acc < ACC_BROKEN else "FAIL")
    print(f"  accuracy {acc:.3f} in [{ACC_PASS[0]}, {ACC_PASS[1]}] -> {acc_v}")
    land_v = ("PASS" if vl >= VAL_LANDING_PASS else
              "FAIL-ATTRIBUTION (the 90 MB corpus matters)" if vl < VAL_LANDING_ATTR
              else "WARN")
    print(f"  val landing {100 * vl:.1f}% >= {100 * VAL_LANDING_PASS:.0f}% -> {land_v}")
    print(f"  hist landing {100 * ah:.1f}%  (the '4 MB of train history' the row cites)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
