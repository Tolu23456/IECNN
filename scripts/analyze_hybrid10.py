#!/usr/bin/env python3
"""Pure-Python analysis of GPU10 ETS/C2 x dense aux matched-budget ablations."""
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
    root = sys.argv[1] if len(sys.argv) > 1 else "results/hybrid_gpu10"
    spath = os.path.join(root, "results", "gpu_hybrid10_summary.json")
    if not os.path.exists(spath):
        raise SystemExit(f"missing {spath}")
    s = json.load(open(spath))
    v = s.get("variants", {})
    for name, rec in v.items():
        mpath = os.path.join(root, "results", f"gpu_hybrid10_{name}.metrics.json")
        if os.path.exists(mpath):
            m = json.load(open(mpath))
            tc = m.get("train_config") or {}
            rec["_compile_mode"] = tc.get("compile_mode")
            rec["_warmup"] = m.get("compile_warmup_sec") or tc.get(
                "compile_warmup_sec", 0.0
            )
    log = ""
    lpath = os.path.join(root, "iecnn-v0-hybrid-gpu10-ets-c2.log")
    if os.path.exists(lpath):
        log = open(lpath, errors="replace").read()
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
            f"{name:26s} bpb {_bpb(r):.5f} params {r.get('params')} "
            f"steps {r.get('steps_completed')} stop={r.get('stop_reason')} "
            f"train_s {r.get('train_elapsed_sec', 0):7.2f} "
            f"wall_s {r.get('wall_sec', 0):7.2f} "
            f"sps {r.get('steps_per_sec', 0):6.1f} "
            f"warm {r.get('_warmup', 0):5.2f}s "
            f"aux={lc.get('aux_prefix', 0.0)} "
            f"ets={mc.get('ets_mode')} eta={mc.get('ets_eta_init')} "
            f"learn={mc.get('ets_learn_eta')} settle={r.get('settle_rate')}"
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
            f"mean {_mean(d):.5f} sd {_sd(d):.5f} "
            f"wins {sum(1 for x in d if x < 0)}/{len(d)}"
        )

    print("== paired same-seed 3-seed ablations ==")
    paired("C_aux0", "Es_aux0")
    paired("C_aux0", "Ev_aux0")
    paired("C_aux025", "Es_aux025")
    paired("C_aux025", "Ev_aux025")
    paired("C_aux025", "Evlearn_aux025")
    paired("Es_aux0", "Es_aux025")
    paired("Ev_aux0", "Ev_aux025")
    print("== eta=0 plumbing (seed 0) ==")
    for name in ("C_aux0_s0", "E0_aux0_s0", "E0v_aux0_s0"):
        if name in v:
            print(f"{name:26s} bpb {_bpb(v[name]):.6f} params {v[name].get('params')}")
    print("== ETS spot-round activity ==")
    for line in log.splitlines():
        if "ets_activity" in line:
            print(line.strip())
    print("== fixed-wall extrapolation probe ==")
    p = os.path.join(root, "results", "gpu_hybrid10_baseline_eqwall_s0.metrics.json")
    if not os.path.exists(p):
        return
    eq = json.load(open(p))
    hist = sorted(eq.get("eval_history") or [], key=lambda x: x.get("elapsed_sec", 0))
    print(
        f"base best {eq.get('best_bpb'):.5f} steps {eq.get('best_step')} "
        f"train_s {eq.get('train_elapsed_sec', 0):.2f}"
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
                f"{name:26s} wall {t:7.2f}s bpb {_bpb(r):.5f} "
                f"vs baseline@time {h['bpb']:.5f} (step {h['step']}) "
                f"gap {_bpb(r) - h['bpb']:+.5f}"
            )


if __name__ == "__main__":
    main()
