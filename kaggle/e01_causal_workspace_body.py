# E01 causal next-token workspace (K=1, W=15, chain readout OFF, factorized
# settlement). Two stages selected by E01_STAGE:
#   screen: 1,000-step seed-0 screen of N=1, N=4, and their uniform-dot
#           no-dots controls, plus a 1,000-step matched Transformer anchor.
#   full:   5,000-step seed-0 runs of the same four E01 variants, the exact
#           flag-off reference ablation (previous best chain model), and the
#           matched Transformer anchor. All E01 variants score the exact same
#           377,672 target token positions (94,418 baseline K=4 blocks) on
#           the fixed 500 KB val slice with full-val evaluation and round bpb.
import glob
import hashlib
import json
import math
import os
import platform
import shutil
import sys
import time

KERNEL_START = time.time()
STAGE = os.environ.get("E01_STAGE", "screen").strip().lower()
if STAGE not in ("screen", "full"):
    raise SystemExit(f"unknown E01_STAGE {STAGE!r}")
WORK = f"/tmp/iecnn_work/e01_{STAGE}"
os.makedirs(WORK, exist_ok=True)
os.makedirs("/kaggle/working/results", exist_ok=True)

if not torch.cuda.is_available():
    raise SystemExit("E01 requires a CUDA T4 kernel; no CUDA device visible")
DEVICE_NAME = torch.cuda.get_device_name(0)
DEVICE_ARG = "cuda"
print("device:", DEVICE_NAME, "torch", torch.__version__,
      "cuda", torch.version.cuda, "stage", STAGE, flush=True)

ENV_INFO = {
    "python": sys.version,
    "platform": platform.platform(),
    "torch": torch.__version__,
    "torch_version_cuda": torch.version.cuda,
    "cudnn": torch.backends.cudnn.version(),
    "cuda_available": torch.cuda.is_available(),
    "device_name": DEVICE_NAME,
    "device_count": torch.cuda.device_count(),
    "device_capability": list(torch.cuda.get_device_capability(0)),
    "float32_matmul_precision": torch.get_float32_matmul_precision(),
}

cands = []
for root in ("/kaggle/input",):
    for path in glob.glob(root + "/**/*", recursive=True):
        try:
            if os.path.isfile(path) and os.path.getsize(path) >= 99_000_000:
                cands.append((os.path.getsize(path), path))
        except OSError:
            pass
cands.sort(reverse=True)
if not cands:
    raise SystemExit("enwik8 raw file not found under /kaggle/input")
raw_path = cands[0][1]
print("raw enwik8:", raw_path, cands[0][0], flush=True)

UBM_BYTES = 200_000
TRAIN_BYTES = 10_000_000
VAL_BYTES = 500_000
BATCH = 32
BASE_BLOCKS = 94418
TARGET_POSITIONS = BASE_BLOCKS * 4  # 377672 tokens scored by baseline K=4
EVAL_BATCH = 256
SEED = 0
MAX_PARAMS = 64316
STEPS = 1000 if STAGE == "screen" else 5000
EXPECTED_UBM_FP = (
    "20486802c948015c70e06b26ccd97cb8ae3f69b8c6731cf4c0a4d42481f54229"
)
EXPECTED_TARGET_BYTES = 499996

run([
    sys.executable, "scripts/prepare_enwik8.py",
    "--input", raw_path, "--out-dir", WORK,
    "--ubm-train-bytes", str(UBM_BYTES),
    "--max-compounds", "32", "--max-len", "6", "--min-occ", "3", "--mu", "2.0",
], check=True)

def _head(src, dst, n):
    with open(src, "rb") as f, open(dst, "wb") as g:
        g.write(f.read(n))

train_slice = os.path.join(WORK, "train_slice.bin")
val_slice = os.path.join(WORK, "val_slice.bin")
_head(os.path.join(WORK, "train.bin"), train_slice, TRAIN_BYTES)
_head(os.path.join(WORK, "val.bin"), val_slice, VAL_BYTES)

manifest = json.load(open(os.path.join(WORK, "manifest.json")))
manifest[f"e01_{STAGE}"] = {
    "purpose": f"E01 causal next-token workspace {STAGE} stage",
    "stage": STAGE,
    "pilot_train_bytes": TRAIN_BYTES,
    "pilot_val_bytes": VAL_BYTES,
    "ubm_trained_on_bytes": UBM_BYTES,
    "test_used": False,
    "pilot_train_sha256": hashlib.sha256(open(train_slice, "rb").read()).hexdigest(),
    "pilot_val_sha256": hashlib.sha256(open(val_slice, "rb").read()).hexdigest(),
    "environment": ENV_INFO,
    "seed": SEED,
    "steps": STEPS,
    "batch_size": BATCH,
    "baseline_eval_blocks": BASE_BLOCKS,
    "e01_target_positions": TARGET_POSITIONS,
    "eval_batch_size": EVAL_BATCH,
}
if manifest.get("ubm", {}).get("training_fingerprint") != EXPECTED_UBM_FP:
    raise SystemExit(
        "UBM fingerprint mismatch: "
        + str(manifest.get("ubm", {}).get("training_fingerprint"))
    )
if manifest["ubm"].get("vocab_size") != 543:
    raise SystemExit("UBM vocab mismatch: " + str(manifest["ubm"].get("vocab_size")))

from iecnn.baseline import BaselineTransformer, TransformerConfig  # noqa: E402
from iecnn.torch_model import IECNN, IECNNConfig  # noqa: E402
from iecnn.train import evaluate  # noqa: E402
from iecnn.ubm import UBM  # noqa: E402

sys.path.insert(0, os.path.join(ROOT, "scripts"))
from train_baseline import evaluate_baseline  # noqa: E402

ubm_path = os.path.join(WORK, "ubm.json")
ubm = UBM.load(ubm_path)
val_tokens = ubm.encode(open(val_slice, "rb").read())
val_tokens_t = torch.tensor(val_tokens, dtype=torch.long, device=DEVICE_ARG)
train_tokens = ubm.encode(open(train_slice, "rb").read())
print("encoded train tokens:", len(train_tokens), "encoded val tokens:",
      len(val_tokens), "baseline full-val blocks:", BASE_BLOCKS,
      "e01 target positions:", TARGET_POSITIONS, flush=True)

run_dir = os.path.join(WORK, "runs")
os.makedirs(run_dir, exist_ok=True)
records_dir = "/kaggle/working/results"
prefix = f"e01_{STAGE}"


def save_json(path, obj):
    with open(path, "w") as f:
        json.dump(obj, f, indent=2)


def load_best_iecnn(best_path):
    ckpt = torch.load(best_path, map_location="cpu", weights_only=False)
    mc = dict(ckpt["model_config"])
    mc["vocab_size"] = ubm.vocab_size
    cfg = IECNNConfig(**mc)
    model = IECNN(cfg).to(DEVICE_ARG)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, cfg, ckpt


def load_best_baseline(best_path):
    ckpt = torch.load(best_path, map_location="cpu", weights_only=False)
    mc = dict(ckpt["model_config"])
    mc["vocab_size"] = ubm.vocab_size
    cfg = TransformerConfig(**mc)
    model = BaselineTransformer(cfg).to(DEVICE_ARG)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, cfg, ckpt


def run_iecnn_variant(name, cfg_rel):
    cfg_path = os.path.join(ROOT, cfg_rel)
    cfg_record_path = os.path.join(records_dir, f"{prefix}_{name}.config.json")
    shutil.copy2(cfg_path, cfg_record_path)
    out_path = os.path.join(run_dir, f"{prefix}_{name}.pt")
    t0 = time.time()
    run([
        sys.executable, "scripts/train_iecnn.py",
        "--config", cfg_path, "--ubm", ubm_path,
        "--train", train_slice, "--val", val_slice,
        "--out", out_path, "--device", DEVICE_ARG,
        "--steps", str(STEPS), "--batch-size", str(BATCH), "--seed", str(SEED),
    ], check=True)
    wall_sec = time.time() - t0
    rec_path = out_path[:-3] + ".metrics.json"
    rec = json.load(open(rec_path))
    metrics_record_path = os.path.join(records_dir, f"{prefix}_{name}.metrics.json")
    shutil.copy2(rec_path, metrics_record_path)
    if rec["train_config"].get("steps_completed") != STEPS:
        raise SystemExit(f"{name} completed fewer than {STEPS} steps")
    if rec["train_config"].get("stop_reason") != "steps":
        raise SystemExit(f"{name} stop_reason != steps")

    best_path = out_path[:-3] + ".best.pt"
    model, cfg, ckpt = load_best_iecnn(best_path)
    params = sum(p.numel() for p in model.parameters())
    if params > MAX_PARAMS:
        raise SystemExit(f"{name} params {params} > {MAX_PARAMS}")
    if cfg.causal_workspace and (cfg.block_size != 1 or cfg.prefix_window != 15):
        raise SystemExit(f"{name} causal workspace must be K=1 W=15")
    if cfg.causal_workspace and cfg.joint_mode != "factorized":
        raise SystemExit(f"{name} chain readout must be OFF")
    if name.startswith("nodots_") and not cfg.uniform_dots:
        raise SystemExit(f"{name} is missing uniform_dots=True")

    t_eval = time.time()
    max_blocks = TARGET_POSITIONS if cfg.block_size == 1 else None
    full = evaluate(
        model, val_tokens_t, ubm, cfg,
        batch_size=EVAL_BATCH, max_blocks=max_blocks, device=DEVICE_ARG,
        record_round_bpb=True,
    )
    full_eval_sec = time.time() - t_eval
    expected_blocks = TARGET_POSITIONS if cfg.block_size == 1 else BASE_BLOCKS
    if full.get("blocks") != expected_blocks:
        raise SystemExit(
            f"{name} full-val blocks {full.get('blocks')} != {expected_blocks}"
        )
    if full.get("bytes") != EXPECTED_TARGET_BYTES:
        raise SystemExit(
            f"{name} full-val target bytes {full.get('bytes')} != "
            f"{EXPECTED_TARGET_BYTES} (target positions differ from baseline)"
        )
    if len(full.get("round_bpb", [])) != cfg.max_rounds:
        raise SystemExit(f"{name} missing per-round bpb")
    final_round_gap = abs(full["round_bpb"][-1] - full["bpb"])
    if final_round_gap > 1e-6:
        raise SystemExit(
            f"{name} final round bpb differs from bpb by {final_round_gap}"
        )
    uniform_expected = None
    if cfg.uniform_dots:
        uniform_expected = (
            math.log(max(2, ubm.vocab_size)) / math.log(2.0)
            * TARGET_POSITIONS / EXPECTED_TARGET_BYTES
        )
        if abs(full["bpb"] - uniform_expected) > 1e-3:
            raise SystemExit(
                f"{name} uniform-dot bpb {full['bpb']} != {uniform_expected}"
            )
        if max(abs(x - uniform_expected) for x in full["round_bpb"]) > 1e-3:
            raise SystemExit(f"{name} round bpb is not uniform")

    full_rec = {
        "run": f"{prefix}_{name}",
        "stage": STAGE,
        "variant": name,
        "seed": SEED,
        "params": params,
        "model_config": rec.get("model_config"),
        "loss_config": rec.get("loss_config"),
        "steps_completed": rec["train_config"].get("steps_completed"),
        "stop_reason": rec["train_config"].get("stop_reason"),
        "best_step": rec["best_step"],
        "training_best_bpb_fullval": rec["best_bpb"],
        "training_best_metrics": rec["best_metrics"],
        "causal_workspace": bool(cfg.causal_workspace),
        "uniform_dots": bool(cfg.uniform_dots),
        "joint_mode": cfg.joint_mode,
        "block_size": cfg.block_size,
        "prefix_window": cfg.prefix_window,
        "eval_batch_size": EVAL_BATCH,
        "expected_target_positions": expected_blocks,
        "full_val": full,
        "full_eval_elapsed_sec": full_eval_sec,
        "train_wall_sec": wall_sec,
        "train_elapsed_sec": rec.get("train_elapsed_sec"),
        "steps_per_sec": rec.get("steps_per_sec"),
        "final_round_minus_bpb": final_round_gap,
        "uniform_expected_bpb": uniform_expected,
        "config_record_file": os.path.basename(cfg_record_path),
        "metrics_record_file": os.path.basename(metrics_record_path),
    }
    full_rec_path = os.path.join(records_dir, f"{prefix}_{name}.fullval.json")
    save_json(full_rec_path, full_rec)
    entry = {
        "role": name,
        "stage": STAGE,
        "bpb": float(full["bpb"]),
        "unary_bpb": float(full["unary_bpb"]),
        "accuracy": float(full["accuracy"]),
        "settle_rate": float(full["settle_rate"]),
        "mean_rounds": float(full["mean_rounds"]),
        "blocks": full.get("blocks"),
        "bytes": full.get("bytes"),
        "params": int(params),
        "steps_completed": int(rec["train_config"].get("steps_completed", 0)),
        "stop_reason": rec["train_config"].get("stop_reason"),
        "best_step": int(rec["best_step"]),
        "wall_sec": wall_sec,
        "train_elapsed_sec": rec.get("train_elapsed_sec"),
        "full_eval_elapsed_sec": full_eval_sec,
        "steps_per_sec": rec.get("steps_per_sec"),
        "causal_workspace": bool(cfg.causal_workspace),
        "uniform_dots": bool(cfg.uniform_dots),
        "joint_mode": cfg.joint_mode,
        "round_bpb": full.get("round_bpb"),
        "round_unary_bpb": full.get("round_unary_bpb"),
        "final_round_minus_bpb": final_round_gap,
        "uniform_expected_bpb": uniform_expected,
        "config_file": cfg_record_path,
        "metrics_file": metrics_record_path,
        "fullval_file": full_rec_path,
    }
    print(f"{prefix} variant done:", json.dumps(entry, indent=2), flush=True)
    return entry


def run_baseline_anchor():
    cfg_rel = "configs/g4open/ref_baseline.json"
    cfg_path = os.path.join(ROOT, cfg_rel)
    cfg_record_path = os.path.join(records_dir, f"{prefix}_baseline.config.json")
    shutil.copy2(cfg_path, cfg_record_path)
    out_path = os.path.join(run_dir, f"{prefix}_baseline.pt")
    t0 = time.time()
    run([
        sys.executable, "scripts/train_baseline.py",
        "--config", cfg_path, "--ubm", ubm_path,
        "--train", train_slice, "--val", val_slice,
        "--out", out_path, "--device", DEVICE_ARG,
        "--steps", str(STEPS), "--batch-size", str(BATCH), "--seed", str(SEED),
    ], check=True)
    wall_sec = time.time() - t0
    rec_path = out_path[:-3] + ".metrics.json"
    rec = json.load(open(rec_path))
    metrics_record_path = os.path.join(records_dir, f"{prefix}_baseline.metrics.json")
    shutil.copy2(rec_path, metrics_record_path)
    if rec["train_config"].get("steps_completed") != STEPS:
        raise SystemExit(f"baseline completed fewer than {STEPS} steps")
    if rec["train_config"].get("stop_reason") != "steps":
        raise SystemExit("baseline stop_reason != steps")
    if int(rec["params"]) != MAX_PARAMS:
        raise SystemExit(f"baseline params {rec['params']} != {MAX_PARAMS}")
    best_path = out_path[:-3] + ".best.pt"
    model, cfg, ckpt = load_best_baseline(best_path)
    t_eval = time.time()
    full = evaluate_baseline(
        model, val_tokens_t, ubm, 12, 4,
        batch_size=EVAL_BATCH, max_blocks=None, device=DEVICE_ARG,
    )
    full_eval_sec = time.time() - t_eval
    if full.get("blocks") != BASE_BLOCKS:
        raise SystemExit(f"baseline full-val blocks {full.get('blocks')} != {BASE_BLOCKS}")
    if full.get("bytes") != EXPECTED_TARGET_BYTES:
        raise SystemExit(
            f"baseline full-val target bytes {full.get('bytes')} != "
            f"{EXPECTED_TARGET_BYTES}"
        )
    full_rec = {
        "run": f"{prefix}_baseline",
        "stage": STAGE,
        "model": "baseline",
        "seed": SEED,
        "params": int(rec["params"]),
        "model_config": rec.get("model_config"),
        "steps_completed": rec["train_config"].get("steps_completed"),
        "stop_reason": rec["train_config"].get("stop_reason"),
        "best_step": rec["best_step"],
        "training_best_bpb_fullval": rec["best_bpb"],
        "training_best_metrics": rec["best_metrics"],
        "eval_batch_size": EVAL_BATCH,
        "expected_target_positions": TARGET_POSITIONS,
        "full_val": full,
        "full_eval_elapsed_sec": full_eval_sec,
        "train_wall_sec": wall_sec,
        "train_elapsed_sec": rec.get("train_elapsed_sec"),
        "steps_per_sec": rec.get("steps_per_sec"),
        "config_record_file": os.path.basename(cfg_record_path),
        "metrics_record_file": os.path.basename(metrics_record_path),
    }
    full_rec_path = os.path.join(records_dir, f"{prefix}_baseline.fullval.json")
    save_json(full_rec_path, full_rec)
    entry = {
        "role": "baseline",
        "stage": STAGE,
        "bpb": float(full["bpb"]),
        "accuracy": float(full["accuracy"]),
        "blocks": full.get("blocks"),
        "bytes": full.get("bytes"),
        "params": int(rec["params"]),
        "steps_completed": int(rec["train_config"].get("steps_completed", 0)),
        "stop_reason": rec["train_config"].get("stop_reason"),
        "best_step": int(rec["best_step"]),
        "wall_sec": wall_sec,
        "train_elapsed_sec": rec.get("train_elapsed_sec"),
        "full_eval_elapsed_sec": full_eval_sec,
        "steps_per_sec": rec.get("steps_per_sec"),
        "per_spot_bpb": full.get("per_spot_bpb"),
        "config_file": cfg_record_path,
        "metrics_file": metrics_record_path,
        "fullval_file": full_rec_path,
    }
    print(f"{prefix} baseline done:", json.dumps(entry, indent=2), flush=True)
    return entry


VARIANTS = [
    ("causal_n1", "configs/g4open/e01_causal_n1.json"),
    ("causal_n4", "configs/g4open/e01_causal_n4.json"),
    ("nodots_n1", "configs/g4open/e01_causal_n1_nodots.json"),
    ("nodots_n4", "configs/g4open/e01_causal_n4_nodots.json"),
]
if STAGE == "full":
    VARIANTS.append(("flagoff_ref", "configs/g4open/e01_flagoff_ref.json"))

runs = {}
for name, cfg_rel in VARIANTS:
    runs[name] = run_iecnn_variant(name, cfg_rel)
runs["baseline"] = run_baseline_anchor()

contrasts = {}
if "causal_n1" in runs:
    contrasts["causal_n1_minus_nodots_n1"] = (
        runs["causal_n1"]["bpb"] - runs["nodots_n1"]["bpb"]
    )
    contrasts["causal_n4_minus_nodots_n4"] = (
        runs["causal_n4"]["bpb"] - runs["nodots_n4"]["bpb"]
    )
    contrasts["causal_n1_minus_baseline"] = (
        runs["causal_n1"]["bpb"] - runs["baseline"]["bpb"]
    )
    contrasts["causal_n4_minus_baseline"] = (
        runs["causal_n4"]["bpb"] - runs["baseline"]["bpb"]
    )
contrasts["n4_minus_n1"] = (
    runs["causal_n4"]["bpb"] - runs["causal_n1"]["bpb"]
)
if "flagoff_ref" in runs:
    contrasts["flagoff_ref_minus_p04_A"] = (
        runs["flagoff_ref"]["bpb"] - 3.2095936623000982
    )

summary = {
    "prompt": "E01 causal next-token workspace (K=1)",
    "stage": STAGE,
    "dataset": "enwik8",
    "accelerator": "cuda",
    "device": DEVICE_ARG,
    "device_name": DEVICE_NAME,
    "environment": ENV_INFO,
    "seed": SEED,
    "steps_requested": STEPS,
    "batch_size": BATCH,
    "baseline_eval_blocks": BASE_BLOCKS,
    "e01_target_positions": TARGET_POSITIONS,
    "eval_batch_size": EVAL_BATCH,
    "pilot_train_bytes": TRAIN_BYTES,
    "pilot_val_bytes": VAL_BYTES,
    "ubm_trained_on_bytes": UBM_BYTES,
    "ubm_vocab": manifest["ubm"]["vocab_size"],
    "ubm_fingerprint": manifest["ubm"]["training_fingerprint"],
    "encoded_train_tokens": len(train_tokens),
    "encoded_val_tokens": len(val_tokens),
    "runs": runs,
    "contrasts": contrasts,
    "total_kernel_sec": time.time() - KERNEL_START,
}
save_json(os.path.join(records_dir, f"{prefix}_summary.json"), summary)
save_json(os.path.join(records_dir, f"{prefix}_manifest.json"), manifest)
shutil.copy2(ubm_path, os.path.join(records_dir, f"{prefix}_ubm.json"))
print(json.dumps(summary, indent=2), flush=True)
print(f"E01_{STAGE.upper()}_DONE", flush=True)
