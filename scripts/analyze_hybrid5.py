#!/usr/bin/env python3
"""Analyze the GPU5 hybrid diagnostic (unconstrained experiment branch).

Reads pulled records in ``results/hybrid_gpu5/`` and reports parity,
compile throughput/parity, settlement contribution, merge ablation,
component profile, and equal-clock comparison using baseline eval history.
Pure Python (no torch needed).
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path


def _load(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def _metrics(root: Path) -> dict[str, dict]:
    out: dict[str, dict] = {}
    for p in sorted((root / "results").glob("gpu_hybrid5_*.metrics.json")):
        name = p.name[len("gpu_hybrid5_") : -len(".metrics.json")]
        out[name] = _load(p)
    return out


def _baseline_at(times: list[float], history: list[dict]) -> list[dict]:
    """Best baseline eval with elapsed_sec <= each time (chronological history)."""
    res = []
    hist = [h for h in history if h.get("elapsed_sec") is not None]
    for t in times:
        eligible = [h for h in hist if h["elapsed_sec"] <= t + 1e-9]
        last = eligible[-1] if eligible else hist[0]
        best = min(eligible, key=lambda h: h["bpb"]) if eligible else None
        res.append(
            {
                "time": t,
                "last_step": last["step"],
                "last_elapsed": last["elapsed_sec"],
                "last_bpb": last["bpb"],
                "best_bpb": best["bpb"] if best else None,
                "best_step": best["step"] if best else None,
                "best_elapsed": best["elapsed_sec"] if best else None,
            }
        )
    return res


def main(argv: list[str]) -> int:
    root = Path(argv[1] if len(argv) > 1 else "results/hybrid_gpu5")
    summary = _load(root / "results" / "gpu_hybrid5_summary.json")
    manifest = _load(root / "results" / "gpu_hybrid5_manifest.json")
    metrics = _metrics(root)

    print("== protocol ==")
    for key in (
        "accelerator",
        "device_name",
        "torch",
        "steps_requested",
        "batch_size",
        "eval_blocks",
        "ubm_vocab",
        "ubm_fingerprint",
        "manifest_train_sha256",
        "manifest_val_sha256",
        "pilot_train_sha256",
        "pilot_val_sha256",
        "test_used",
    ):
        if key in summary:
            print(f"{key}: {summary[key]}")
    run_manifest = manifest.get("gpu_hybrid_run", {})
    print(
        "manifest gpu_hybrid_run:",
        {k: run_manifest.get(k) for k in ("test_used", "pilot_train_sha256",
                                          "pilot_val_sha256")},
    )
    if "component_profile_ms" in summary:
        print("component_profile_ms:", summary["component_profile_ms"])

    print("\n== runs ==")
    for name, r in metrics.items():
        tc = r.get("train_config", {})
        mc = r.get("model_config", {})
        bm = r.get("best_metrics") or {}
        print(
            f"{name:34s} bpb {r['best_bpb']:.5f} params {r.get('params')} "
            f"steps {tc.get('steps_completed')} stop={tc.get('stop_reason')} "
            f"train_s {r.get('train_elapsed_sec', 0):7.2f} "
            f"sps {r.get('steps_per_sec', 0):6.1f} "
            f"compile={tc.get('compile')} req={tc.get('compile_requested')} "
            f"warm {tc.get('compile_warmup_sec', 0):.2f}s "
            f"settle {bm.get('settle_rate')} rounds {bm.get('mean_rounds')} "
            f"unary {bm.get('unary_bpb', 0):.4f} acc {bm.get('accuracy', 0):.4f} "
            f"rounds_cfg {mc.get('max_rounds')} sr {mc.get('stable_rounds')} "
            f"merge {mc.get('merge_mode')}"
        )

    print("\n== parity / compile ==")
    if "m103_claim15_s0" in metrics:
        got = metrics["m103_claim15_s0"]["best_bpb"]
        print(f"m103_claim15_s0 {got:.6f} vs GPU4 2.9324 delta {got - 2.9324:+.6f}")
    if "m103_claim15_compile_s0" in metrics and "m103_claim15_s0" in metrics:
        a = metrics["m103_claim15_s0"]
        b = metrics["m103_claim15_compile_s0"]
        speed = a["train_elapsed_sec"] / max(b["train_elapsed_sec"], 1e-9)
        print(
            f"compile bpb {b['best_bpb']:.6f} delta {b['best_bpb'] - a['best_bpb']:+.6f} "
            f"train_s {b['train_elapsed_sec']:.2f} vs {a['train_elapsed_sec']:.2f} "
            f"speedup {speed:.3f}x compile={b['train_config'].get('compile')} "
            f"warmup {b['train_config'].get('compile_warmup_sec', 0):.2f}s"
        )

    print("\n== settlement ==")
    for prefix in ("m103_claim15_r3sr1", "m103_claim15_r3sr2"):
        recs = [metrics[f"{prefix}_s{s}"] for s in (0, 1, 2)
                if f"{prefix}_s{s}" in metrics]
        if recs:
            vals = [r["best_bpb"] for r in recs]
            mean = sum(vals) / len(vals)
            sd = (sum((x - mean) ** 2 for x in vals) / max(1, len(vals) - 1)) ** 0.5
            times = [r["train_elapsed_sec"] for r in recs]
            print(
                f"{prefix}: bpb {vals} mean {mean:.4f} sd {sd:.4f} "
                f"mean_time {sum(times) / len(times):.1f}s "
                f"settle {[(r.get('best_metrics') or {}).get('settle_rate') for r in recs]}"
            )
    base = [metrics.get(f"m103_claim15_r3sr1_s{s}") for s in (0, 1, 2)]
    other = [metrics.get(f"m103_claim15_r3sr2_s{s}") for s in (0, 1, 2)]
    if all(base) and all(other):
        deltas = [a["best_bpb"] - b["best_bpb"] for a, b in zip(base, other)]
        print(
            "r3sr1 - r3sr2 per seed:",
            [round(d, 5) for d in deltas],
            "mean", round(sum(deltas) / 3, 5),
        )
    for label, ref_key, ref_bpb in (
        ("m103_claim15_r2sr1_s0", None, 2.9329),
        ("m103_claim15_r4sr1_s0", "m103_claim15_s0", None),
        ("m103_claim15_plain_s0", "m103_claim15_s0", None),
    ):
        if label in metrics:
            r = metrics[label]
            if ref_key and ref_key in metrics:
                ref_bpb = metrics[ref_key]["best_bpb"]
            delta = f" delta {r['best_bpb'] - ref_bpb:+.6f}" if ref_bpb is not None else ""
            bm = r.get("best_metrics") or {}
            print(
                f"{label}: bpb {r['best_bpb']:.6f}{delta} "
                f"settle {bm.get('settle_rate')} rounds {bm.get('mean_rounds')} "
                f"train_s {r['train_elapsed_sec']:.2f}"
            )

    print("\n== equal clock (baseline eval history) ==")
    eq = summary.get("equal_clock", {})
    print("equal_clock:", eq)
    base_rec = None
    for p in sorted(root.rglob("gpu_hybrid5_baseline_eqclock_s0.metrics.json")):
        base_rec = _load(p)
    if base_rec is None:
        for p in sorted(root.rglob("*.metrics.json")):
            r = _load(p)
            if str(r.get("config_path", "")).find("baseline") >= 0:
                base_rec = r
    if base_rec is not None:
        hist = base_rec.get("eval_history") or []
        print(
            f"baseline_eqclock best {base_rec['best_bpb']:.5f} "
            f"steps {base_rec['train_config'].get('steps_completed')} "
            f"train_s {base_rec['train_elapsed_sec']:.2f} hist {len(hist)}"
        )
        if hist:
            print("first/last eval_history:", hist[0], hist[-1])
        times = []
        labels = []
        for name, r in metrics.items():
            if not name.startswith("m103_"):
                continue
            times.append(r["train_elapsed_sec"])
            labels.append(name)
        if hist and times:
            rows = _baseline_at(times, hist)
            for name, r, row in zip(labels, [metrics[n] for n in labels], rows):
                print(
                    f"{name:30s} t {r['train_elapsed_sec']:7.2f}s "
                    f"bpb {r['best_bpb']:.4f} vs baseline@time "
                    f"{row['last_bpb']:.4f} (step {row['last_step']}, t {row['last_elapsed']:.1f}s) "
                    f"gap {r['best_bpb'] - row['last_bpb']:+.4f}"
                )
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
