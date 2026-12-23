#!/usr/bin/env python3
"""Run the G3 synthetic gate: data -> UBM -> IECNN full/ablations (+baseline).

Requires PyTorch for training (run on CPU/GPU or Kaggle T4). Writes per-variant
``*.metrics.json`` records and a combined ``gate_summary.json``. Use ``--strict``
to make the process exit nonzero if a gate check fails.

The checks are deliberately simple observability gates, not a claim of quality:
  - full model learns: val bpb below the uniform-token baseline,
  - multi-round benefit: full val bpb < R=1 val bpb,
  - settling observed: full eval settle_rate > 0 and mean_rounds > 1,
  - baseline comparison: full val bpb vs matched tiny Transformer.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from iecnn.synthetic import TASKS, make_stream  # noqa: E402
from iecnn.ubm import UBM  # noqa: E402


def _run(cmd: list[str]) -> None:
    print("+", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--task", choices=TASKS, default="copy")
    p.add_argument("--work-dir", default="runs/synth_gate")
    p.add_argument("--steps", type=int, default=100)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--train-bytes", type=int, default=16384)
    p.add_argument("--val-bytes", type=int, default=2048)
    p.add_argument("--max-compounds", type=int, default=0,
                   help="default 0 (atomic/byte UBM) keeps synthetic task structure; "
                        "hierarchical compounding can collapse periodic streams")
    p.add_argument("--variants", default="full,r1,plain_average,no_cost,no_bid_loss,shared_dots,baseline")
    p.add_argument("--strict", action="store_true")
    args = p.parse_args()

    work = Path(args.work_dir) / args.task
    data = work / "data"
    runs = work / "runs"
    data.mkdir(parents=True, exist_ok=True)
    runs.mkdir(parents=True, exist_ok=True)

    train_b = data / "train.bin"
    val_b = data / "val.bin"
    if not train_b.exists():
        train_b.write_bytes(make_stream(args.task, args.train_bytes, args.seed))
    if not val_b.exists():
        val_b.write_bytes(make_stream(args.task, args.val_bytes, args.seed))

    ubm_path = data / "ubm.json"
    if not ubm_path.exists():
        tok = UBM.train(
            train_b.read_bytes(),
            max_compounds=args.max_compounds,
            max_len=4,
            min_occ=2,
            mu=1.5,
        )
        tok.save(ubm_path)
    ubm = UBM.load(ubm_path)
    val_tokens = ubm.encode(val_b.read_bytes())
    val_bytes = sum(ubm.token_byte_length(t) for t in val_tokens)
    uniform_bpb = math.log2(max(2, ubm.vocab_size)) * len(val_tokens) / max(1, val_bytes)

    variants = [v.strip() for v in args.variants.split(",") if v.strip()]
    variant_configs = {
        "full": ROOT / "configs" / "v0_tiny.json",
        "r1": ROOT / "configs" / "ablations" / "r1.json",
        "plain_average": ROOT / "configs" / "ablations" / "plain_average.json",
        "no_cost": ROOT / "configs" / "ablations" / "no_cost.json",
        "no_bid_loss": ROOT / "configs" / "ablations" / "no_bid_loss.json",
        "shared_dots": ROOT / "configs" / "ablations" / "shared_dots.json",
        "order_blind_prefix": ROOT / "configs" / "ablations" / "order_blind_prefix.json",
        "single_dot": ROOT / "configs" / "ablations" / "single_dot.json",
        "voluntary_extras": ROOT / "configs" / "ablations" / "voluntary_extras.json",
    }
    results: dict[str, dict] = {}
    env_python = sys.executable
    for name in variants:
        out_path = runs / f"{name}.pt"
        if name == "baseline":
            cmd = [
                env_python, str(ROOT / "scripts" / "train_baseline.py"),
                "--config", str(ROOT / "configs" / "baseline_tiny.json"),
                "--ubm", str(ubm_path), "--train", str(train_b), "--val", str(val_b),
                "--out", str(out_path), "--steps", str(args.steps), "--seed", str(args.seed),
            ]
        elif name in variant_configs:
            cmd = [
                env_python, str(ROOT / "scripts" / "train_iecnn.py"),
                "--config", str(variant_configs[name]),
                "--ubm", str(ubm_path), "--train", str(train_b), "--val", str(val_b),
                "--out", str(out_path), "--steps", str(args.steps), "--seed", str(args.seed),
            ]
        else:
            raise SystemExit(f"unknown variant {name!r}")
        _run(cmd)
        rec_path = out_path.with_suffix(".metrics.json")
        results[name] = json.loads(rec_path.read_text(encoding="utf-8"))

    def bpb_of(name: str) -> float | None:
        rec = results.get(name)
        return None if rec is None else float(rec["best_bpb"])

    full_bpb = bpb_of("full")
    checks: dict[str, object] = {
        "uniform_bpb": uniform_bpb,
        "full_learns": full_bpb is not None and full_bpb < uniform_bpb,
    }
    if "r1" in results and full_bpb is not None:
        checks["multi_round_improves"] = full_bpb < float(results["r1"]["best_bpb"])
    if "full" in results:
        fm = results["full"].get("best_metrics") or {}
        checks["settling_observed"] = (
            float(fm.get("settle_rate", 0.0)) > 0.0
            and float(fm.get("mean_rounds", 0.0)) > 1.0
        )
        checks["dots_differ_by_construction"] = not bool(
            results["full"].get("model_config", {}).get("share_dot_weights", False)
        )
        accs = fm.get("claim_accuracy_by_dot") or []
        calibs = fm.get("claim_calibration_mse_by_dot") or []
        checks["dots_show_distinct_claim_behavior"] = (
            (len(accs) > 1 and (max(accs) - min(accs)) > 1e-3)
            or (len(calibs) > 1 and (max(calibs) - min(calibs)) > 1e-3)
        )
    if "baseline" in results:
        checks["baseline_bpb"] = results["baseline"]["best_bpb"]
        if full_bpb is not None:
            checks["full_below_baseline"] = full_bpb < float(results["baseline"]["best_bpb"])

    summary = {
        "task": args.task, "steps": args.steps, "seed": args.seed,
        "ubm_vocab": ubm.vocab_size, "uniform_bpb": uniform_bpb,
        "variants": {k: {"best_bpb": v["best_bpb"], "params": v["params"]} for k, v in results.items()},
        "checks": checks,
    }
    summary_path = work / "gate_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    if args.strict and not all(bool(v) for v in checks.values() if isinstance(v, bool)):
        raise SystemExit("synthetic gate checks failed")


if __name__ == "__main__":
    main()
