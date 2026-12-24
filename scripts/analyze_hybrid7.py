#!/usr/bin/env python3
"""Pure-Python analysis of GPU7 dense prefix auxiliary loss diagnostics.

Reads results/hybrid_gpu7/results/gpu_hybrid7_summary.json (plus per-run
metrics), prints paired same-seed aux deltas, matched 5k step/compute comparison
against compiled and eager baselines, and the fixed-wall extrapolation probe.
Never reads test data.
"""
import json
import os
import sys


def _mean(vals):
    return sum(vals) / len(vals) if vals else 0.0


def _sd(vals):
    if len(vals) < 2:
        return 0.0
    m = _mean(vals)
    return (sum((x - m) ** 2 for x in vals) / (len(vals) - 1)) ** 0.5


def _bpb(rec):
    return float(rec.get("best_bpb") or rec.get("bpb") or 0.0)


def main():
    root = sys.argv[1] if len(sys.argv) > 1 else "results/hybrid_gpu7"
    spath = os.path.join(root, "results", "gpu_hybrid7_summary.json")
    if not os.path.exists(spath):
        raise SystemExit(f"missing {spath}")
    s = json.load(open(spath))
    v = s.get("variants", {})
    for name, rec in v.items():
        mpath = os.path.join(root, "results", f"gpu_hybrid7_{name}.metrics.json")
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
              "total_kernel_sec", "equal_wall", "parity_reference_bpb"):
        print(f"{k}: {s.get(k)}")
    print("== runs ==")
    for name in sorted(v):
        r = v[name]
        lc = r.get("loss_config") or {}
        mc = r.get("model_config") or {}
        print(
            f"{name:28s} bpb {_bpb(r):.5f} params {r.get('params')} "
            f"steps {r.get('steps_completed')} stop={r.get('stop_reason')} "
            f"train_s {r.get('train_elapsed_sec', 0):7.2f} "
            f"wall_s {r.get('wall_sec', 0):7.2f} "
            f"sps {r.get('steps_per_sec', 0):6.1f} "
            f"warm {r.get('_warmup', 0):5.2f}s mode={r.get('_compile_mode')} "
            f"aux={lc.get('aux_prefix', 0.0)} claim={lc.get('claim')} "
            f"rounds {mc.get('max_rounds')} sr {mc.get('stable_rounds')} "
            f"settle {r.get('settle_rate')}"
        )
    print("== paired same-seed dense-prefix aux ablation (r2sr1, reduce-overhead) ==")
    for off, on in (("aux0_r2", "aux025_r2"), ("aux0_r2", "aux010_r2"),
                    ("aux0_r2", "aux050_r2")):
        seeds = (0, 1, 2) if on == "aux025_r2" else (0,)
        a = [v[f"{off}_s{sd}"] for sd in seeds if f"{off}_s{sd}" in v]
        b = [v[f"{on}_s{sd}"] for sd in seeds if f"{on}_s{sd}" in v]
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
    print("== matched 5k step and compute vs baseline (T4, compiled reduce-overhead) ==")
    for name in ("aux0_r2_s0", "aux025_r2_s0", "aux010_r2_s0",
                 "aux010_r4_s0", "baseline_compile_ro_s0"):
        if name in v:
            r = v[name]
            print(
                f"{name:28s} bpb {_bpb(r):.5f} train_s {r.get('train_elapsed_sec', 0):6.2f} "
                f"warm {r.get('_warmup', 0):5.2f}s total_train+warm "
                f"{r.get('train_elapsed_sec', 0) + r.get('_warmup', 0):6.2f}s "
                f"sps {r.get('steps_per_sec', 0):6.1f} "
                f"ms/step {1000.0 / max(r.get('steps_per_sec', 1e-9), 1e-9):.3f}"
            )
    print("== fixed-wall extrapolation probe (baseline gets ~3x tokens) ==")
    eq = None
    for name in ("baseline_eqwall_s0", "baseline_eqclock_s0"):
        p = os.path.join(root, "results", f"gpu_hybrid7_{name}.metrics.json")
        if os.path.exists(p):
            eq = json.load(open(p))
            break
    if eq is None:
        p = "results/hybrid_gpu6/results/gpu_hybrid6_baseline_eqclock_s0.metrics.json"
        if os.path.exists(p):
            eq = json.load(open(p))
    if eq is None:
        return
    hist = sorted(eq.get("eval_history") or [], key=lambda x: x.get("elapsed_sec", 0))
    print(
        f"base best {eq.get('best_bpb'):.5f} steps {eq.get('best_step')} "
        f"train_s {eq.get('train_elapsed_sec', 0):.2f} hist {len(hist)}"
    )
    for name in sorted(v):
        r = v[name]
        if r.get("meta", {}).get("kind") != "iecnn":
            continue
        t = r.get("wall_sec") or r.get("train_elapsed_sec") or 0.0
        at = [h for h in hist if h.get("elapsed_sec", 0) <= t]
        if at:
            h = at[-1]
            print(
                f"{name:28s} wall {t:7.2f}s bpb {_bpb(r):.5f} "
                f"vs baseline@time {h['bpb']:.5f} (step {h['step']}, "
                f"t {h['elapsed_sec']:.1f}s) gap {_bpb(r) - h['bpb']:+.5f}"
            )


if __name__ == "__main__":
    main()
