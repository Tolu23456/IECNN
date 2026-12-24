#!/usr/bin/env python3
"""Pure-Python analysis of GPU6 dot-context / compile / 2-round diagnostics.

Reads results/hybrid_gpu6/results/gpu_hybrid6_summary.json (plus GPU5 summary
for equal-clock baseline history) and prints paired dot-context deltas, compile
speedups, settlement contribution and equal-clock gaps. Never reads test data.
"""
import glob
import json
import os
import sys


def _load_summary(pattern):
    files = sorted(glob.glob(pattern))
    if not files:
        return None
    return json.load(open(files[-1]))


def _mean(vals):
    return sum(vals) / len(vals) if vals else 0.0


def _sd(vals):
    if len(vals) < 2:
        return 0.0
    m = _mean(vals)
    return (sum((x - m) ** 2 for x in vals) / (len(vals) - 1)) ** 0.5


def _bpb(rec):
    return float(rec.get("best_bpb") or rec.get("bpb") or 0.0)


def _bm(rec):
    return rec.get("best_metrics") or {}


def _tc(rec):
    return rec.get("train_config") or {}


def main():
    root = sys.argv[1] if len(sys.argv) > 1 else "results/hybrid_gpu6"
    spath = os.path.join(root, "results", "gpu_hybrid6_summary.json")
    if not os.path.exists(spath):
        raise SystemExit(f"missing {spath}")
    s = json.load(open(spath))
    v = s.get("variants", {})
    # summary.json omits compile fields; load per-run metrics for exact records.
    for name, rec in v.items():
        mpath = os.path.join(
            root, "results",
            f"gpu_hybrid6_{name}.metrics.json",
        )
        if os.path.exists(mpath):
            m = json.load(open(mpath))
            tc = m.get("train_config") or {}
            rec["_compile"] = tc.get("compile")
            rec["_compile_mode"] = tc.get("compile_mode")
            rec["_warmup"] = m.get("compile_warmup_sec") or tc.get(
                "compile_warmup_sec", 0.0
            )
    print("== protocol ==")
    for k in ("accelerator", "device_name", "torch", "steps_requested",
              "batch_size", "eval_blocks", "ubm_vocab", "ubm_fingerprint",
              "total_kernel_sec", "equal_clock", "parity_reference_bpb"):
        print(f"{k}: {s.get(k)}")
    print("== runs ==")
    for name in sorted(v):
        r = v[name]
        bm = r.get("best_metrics") or _bm(r)
        tc = _tc(r)
        mc = r.get("model_config") or {}
        print(
            f"{name:30s} bpb {_bpb(r):.5f} params {r.get('params')} "
            f"steps {r.get('steps_completed') or tc.get('steps_completed')} stop={r.get('stop_reason') or tc.get('stop_reason')} "
            f"train_s {r.get('train_elapsed_sec', 0):7.2f} "
            f"wall_s {r.get('wall_sec', 0):7.2f} "
            f"sps {r.get('steps_per_sec', 0):6.1f} "
            f"compile={r.get('_compile')} mode={r.get('_compile_mode')} "
            f"warm {r.get('_warmup', 0):.2f}s "
            f"settle {bm.get('settle_rate')} rounds {bm.get('mean_rounds')} "
            f"rounds_cfg {mc.get('max_rounds')} sr {mc.get('stable_rounds')}"
        )

    print("== paired dot-context ablation (3 seeds, ff=102 matched budget) ==")
    for off, on in (("dc_off_ff102", "dc_on_ff102"),
                    ("dc_off_r2", "dc_on_r2")):
        a = [v[f"{off}_s{sd}"] for sd in (0, 1, 2) if f"{off}_s{sd}" in v]
        b = [v[f"{on}_s{sd}"] for sd in (0, 1, 2) if f"{on}_s{sd}" in v]
        if a and b:
            av = [_bpb(x) for x in a]
            bv = [_bpb(x) for x in b]
            d = [y - x for x, y in zip(av, bv)]
            print(
                f"{off} -> {on}: off {[round(x, 5) for x in av]} "
                f"mean {_mean(av):.4f} sd {_sd(av):.4f}; "
                f"on {[round(x, 5) for x in bv]} mean {_mean(bv):.4f} "
                f"sd {_sd(bv):.4f}; delta(on-off) {[round(x, 5) for x in d]} "
                f"mean {_mean(d):.5f}"
            )

    print("== compile / round parity ==")
    pairs = (
        ("r2_ff103_compile_s0", "m103_claim15_r2sr1_s0", "gpu5", 2.932916),
        ("dc_on_ff102_s0", "dc_on_ff102_ro_s0", "gpu6", None),
        ("r2_ff103_compile_s0", "dc_off_r2_s0", "gpu6", None),
    )
    for a, b, _, ref in pairs:
        if a in v and (b in v or ref is not None):
            av = _bpb(v[a])
            bv = _bpb(v[b]) if b in v else ref
            print(
                f"{a} {av:.6f} vs {b} {bv:.6f} delta {av - bv:+.6f} "
                f"wall {v[a].get('wall_sec', 0):.2f}s "
                f"vs {v[b].get('wall_sec', 0) if b in v else float('nan'):.2f}s"
            )
    if "baseline_compile_s0" in v:
        rb = v["baseline_compile_s0"]
        print(
            f"baseline_compile_s0 bpb {_bpb(rb):.6f} vs GPU3 seed0 eager 2.9718 "
            f"delta {_bpb(rb) - 2.9718:+.6f} compile={_tc(rb).get('compile')} "
            f"warm {_tc(rb).get('compile_warmup_sec', 0):.2f}s "
            f"sps {rb.get('steps_per_sec', 0):.1f}"
        )

    print("== equal clock (baseline eval history from GPU6/GPU5) ==")
    eq = None
    for path in (
        os.path.join(root, "results", "gpu_hybrid6_baseline_eqclock_s0.metrics.json"),
        "results/hybrid_gpu5/results/gpu_hybrid5_baseline_eqclock_s0.metrics.json",
    ):
        if os.path.exists(path):
            eq = json.load(open(path))
            break
    if eq is None:
        return
    hist = sorted(eq.get("eval_history") or [], key=lambda x: x.get("elapsed_sec", 0))
    print(f"base best {eq.get('best_bpb'):.5f} steps {eq.get('best_step')} "
          f"train_s {eq.get('train_elapsed_sec', 0):.2f} hist {len(hist)}")
    for name in sorted(v):
        r = v[name]
        if r.get("meta", {}).get("kind") != "iecnn":
            continue
        t = r.get("wall_sec") or r.get("train_elapsed_sec") or 0.0
        at = [h for h in hist if h.get("elapsed_sec", 0) <= t]
        if at:
            h = at[-1]
            print(
                f"{name:30s} wall {t:7.2f}s bpb {_bpb(r):.5f} "
                f"vs baseline@time {h['bpb']:.5f} (step {h['step']}, "
                f"t {h['elapsed_sec']:.1f}s) gap {_bpb(r) - h['bpb']:+.5f}"
            )


if __name__ == "__main__":
    main()
