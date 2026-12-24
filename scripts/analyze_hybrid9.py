#!/usr/bin/env python3
"""Pure-Python analysis of GPU9 corrected DFM + dense aux matched-parameter diagnostics."""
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
    root = sys.argv[1] if len(sys.argv) > 1 else "results/hybrid_gpu8"
    spath = os.path.join(root, "results", "gpu_hybrid9_summary.json")
    if not os.path.exists(spath):
        raise SystemExit(f"missing {spath}")
    s = json.load(open(spath))
    v = s.get("variants", {})
    for name, rec in v.items():
        mpath = os.path.join(root, "results", f"gpu_hybrid9_{name}.metrics.json")
        if os.path.exists(mpath):
            m = json.load(open(mpath))
            tc = m.get("train_config") or {}
            rec["_compile_mode"] = tc.get("compile_mode")
            rec["_warmup"] = m.get("compile_warmup_sec") or tc.get(
                "compile_warmup_sec", 0.0
            )
    print("== protocol ==")
    for k in ("accelerator", "device_name", "torch", "steps_requested",
              "batch_size", "eval_blocks", "ubm_vocab", "ubm_fingerprint",
              "total_kernel_sec", "equal_wall"):
        print(f"{k}: {s.get(k)}")
    print("== runs ==")
    for name in sorted(v):
        r = v[name]
        lc = r.get("loss_config") or {}
        mc = r.get("model_config") or {}
        print(
            f"{name:30s} bpb {_bpb(r):.5f} params {r.get('params')} "
            f"steps {r.get('steps_completed')} stop={r.get('stop_reason')} "
            f"train_s {r.get('train_elapsed_sec', 0):7.2f} "
            f"wall_s {r.get('wall_sec', 0):7.2f} "
            f"sps {r.get('steps_per_sec', 0):6.1f} "
            f"warm {r.get('_warmup', 0):5.2f}s mode={r.get('_compile_mode')} "
            f"aux={lc.get('aux_prefix', 0.0)} claim={lc.get('claim')} "
            f"ff={mc.get('chain_attn_ff')} dfm={mc.get('dfm_fast')} "
            f"lam={mc.get('dfm_lambda_init')} rounds {mc.get('max_rounds')} "
            f"settle {r.get('settle_rate')}"
        )

    def paired(a, b, seeds=(0, 1, 2)):
        aa = [v[f"{a}_s{sd}"] for sd in seeds if f"{a}_s{sd}" in v]
        bb = [v[f"{b}_s{sd}"] for sd in seeds if f"{b}_s{sd}" in v]
        if not aa or not bb:
            return
        av = [_bpb(x) for x in aa]
        bv = [_bpb(x) for x in bb]
        d = [y - x for x, y in zip(av, bv)]
        print(
            f"{a} -> {b}: off {[round(x, 5) for x in av]} "
            f"mean {_mean(av):.4f} sd {_sd(av):.4f}; "
            f"on {[round(x, 5) for x in bv]} mean {_mean(bv):.4f} "
            f"sd {_sd(bv):.4f}; delta(on-off) {[round(x, 5) for x in d]} "
            f"mean {_mean(d):.5f} sd {_sd(d):.5f}"
        )

    print("== paired same-seed 3-seed ablations ==")
    paired("ctrl91", "dfm91_l0")
    paired("ctrl91", "dfm91")
    paired("ctrl104", "dfm91")
    paired("ctrl104", "ctrl104_aux")
    paired("ctrl91", "ctrl91_aux")
    paired("dfm91", "dfm91_aux")
    paired("ctrl91_aux", "dfm91_aux")
    paired("ctrl104_aux", "dfm91_aux")
    print("== seed-0 capacity / interaction / round probes ==")
    for name in ("ctrl104_s0", "ctrl91_s0", "dfm91_l0_s0", "dfm91_s0",
                 "ctrl104_aux_s0", "ctrl91_aux_s0", "dfm91_aux_s0",
                 "baseline_compile_ro_s0"):
        if name in v:
            r = v[name]
            print(
                f"{name:30s} bpb {_bpb(r):.5f} params {r.get('params')} "
                f"train+warm {r.get('train_elapsed_sec', 0) + r.get('_warmup', 0):6.2f}s "
                f"sps {r.get('steps_per_sec', 0):6.1f}"
            )
    print("== fixed-wall extrapolation probe (baseline gets >5k steps) ==")
    eq = None
    p = os.path.join(root, "results", "gpu_hybrid9_baseline_eqwall_s0.metrics.json")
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
                f"{name:30s} wall {t:7.2f}s bpb {_bpb(r):.5f} "
                f"vs baseline@time {h['bpb']:.5f} (step {h['step']}, "
                f"t {h['elapsed_sec']:.1f}s) gap {_bpb(r) - h['bpb']:+.5f}"
            )


if __name__ == "__main__":
    main()
