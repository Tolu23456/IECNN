# P03 measure seed noise on enwik8: both reference configs at seeds 0,1,2,
# then evaluate each best checkpoint on all non-overlapping blocks of the
# 500 KB val slice and compare with the 256-block training/eval estimate.
import copy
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
WORK = "/tmp/iecnn_work/p03_noise"
os.makedirs(WORK, exist_ok=True)
os.makedirs("/kaggle/working/results", exist_ok=True)

if not torch.cuda.is_available():
    raise SystemExit("P03 requires a CUDA T4 kernel; no CUDA device visible")
DEVICE_NAME = torch.cuda.get_device_name(0)
DEVICE_ARG = "cuda"
print("device:", DEVICE_NAME, "torch", torch.__version__,
      "cuda", torch.version.cuda, flush=True)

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
STEPS = 5000
BATCH = 32
EVAL_BLOCKS = 256
FULL_EVAL_BATCH = 256
SEEDS = [0, 1, 2]
EXPECTED_UBM_FP = (
    "20486802c948015c70e06b26ccd97cb8ae3f69b8c6731cf4c0a4d42481f54229"
)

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
manifest["p03_noise"] = {
    "purpose": "P03 measure seed noise and compare 256-block vs full-val estimate",
    "pilot_train_bytes": TRAIN_BYTES,
    "pilot_val_bytes": VAL_BYTES,
    "ubm_trained_on_bytes": UBM_BYTES,
    "test_used": False,
    "pilot_train_sha256": hashlib.sha256(open(train_slice, "rb").read()).hexdigest(),
    "pilot_val_sha256": hashlib.sha256(open(val_slice, "rb").read()).hexdigest(),
    "environment": ENV_INFO,
    "seeds": SEEDS,
    "steps": STEPS,
    "batch_size": BATCH,
    "eval_blocks": EVAL_BLOCKS,
    "full_eval_batch_size": FULL_EVAL_BATCH,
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
block_size = 4
full_val_blocks = max(0, (len(val_tokens) - block_size) // block_size + 1)
print("encoded val tokens:", len(val_tokens), "full non-overlapping blocks:",
      full_val_blocks, flush=True)

cfg_dir = os.path.join(WORK, "configs")
run_dir = os.path.join(WORK, "runs")
os.makedirs(cfg_dir, exist_ok=True)
os.makedirs(run_dir, exist_ok=True)


def write_seeded_config(src_rel, dst, seed):
    c = json.load(open(os.path.join(ROOT, src_rel)))
    c["model"]["seed"] = seed
    c["train"]["seed"] = seed
    json.dump(c, open(dst, "w"), indent=2)


def load_best_iecnn(best_path, seed):
    ckpt = torch.load(best_path, map_location="cpu", weights_only=False)
    mc = dict(ckpt["model_config"])
    mc["vocab_size"] = ubm.vocab_size
    cfg = IECNNConfig(**mc)
    model = IECNN(cfg).to(DEVICE_ARG)
    model.load_state_dict(ckpt["state_dict"])
    return model, cfg, ckpt


def load_best_baseline(best_path, seed):
    ckpt = torch.load(best_path, map_location="cpu", weights_only=False)
    mc = dict(ckpt["model_config"])
    mc["vocab_size"] = ubm.vocab_size
    cfg = TransformerConfig(**mc)
    model = BaselineTransformer(cfg).to(DEVICE_ARG)
    model.load_state_dict(ckpt["state_dict"])
    return model, cfg, ckpt


def evaluate_full_iecnn(model, cfg):
    t0 = time.time()
    full = evaluate(
        model, val_tokens_t, ubm, cfg,
        batch_size=FULL_EVAL_BATCH, max_blocks=None, device=DEVICE_ARG,
    )
    dt = time.time() - t0
    t1 = time.time()
    first = evaluate(
        model, val_tokens_t, ubm, cfg,
        batch_size=FULL_EVAL_BATCH, max_blocks=EVAL_BLOCKS, device=DEVICE_ARG,
    )
    return full, dt, first, time.time() - t1


def evaluate_full_baseline(model, cfg):
    t0 = time.time()
    full = evaluate_baseline(
        model, val_tokens_t, ubm, 12, block_size,
        batch_size=FULL_EVAL_BATCH, max_blocks=None, device=DEVICE_ARG,
    )
    dt = time.time() - t0
    t1 = time.time()
    first = evaluate_baseline(
        model, val_tokens_t, ubm, 12, block_size,
        batch_size=FULL_EVAL_BATCH, max_blocks=EVAL_BLOCKS, device=DEVICE_ARG,
    )
    return full, dt, first, time.time() - t1


runs = {}
records_dir = "/kaggle/working/results"


def save_json(path, obj):
    with open(path, "w") as f:
        json.dump(obj, f, indent=2)


for model_name in ("iecnn", "baseline"):
    for seed in SEEDS:
        run_key = f"{model_name}_s{seed}"
        cfg_path = os.path.join(cfg_dir, f"ref_{model_name}_s{seed}.json")
        src_rel = (
            "configs/g4open/ref_iecnn.json"
            if model_name == "iecnn"
            else "configs/g4open/ref_baseline.json"
        )
        write_seeded_config(src_rel, cfg_path, seed)
        out_path = os.path.join(run_dir, f"{run_key}.pt")
        script = (
            "scripts/train_iecnn.py"
            if model_name == "iecnn"
            else "scripts/train_baseline.py"
        )
        t0 = time.time()
        run([
            sys.executable, script,
            "--config", cfg_path, "--ubm", ubm_path,
            "--train", train_slice, "--val", val_slice,
            "--out", out_path, "--device", DEVICE_ARG,
            "--steps", str(STEPS), "--batch-size", str(BATCH), "--seed", str(seed),
        ], check=True)
        wall_sec = time.time() - t0
        rec_path = out_path[:-3] + ".metrics.json"
        rec = json.load(open(rec_path))
        shutil.copy2(rec_path, os.path.join(records_dir, f"p03_{run_key}.metrics.json"))

        best_path = out_path[:-3] + ".best.pt"
        if model_name == "iecnn":
            model, cfg, ckpt = load_best_iecnn(best_path, seed)
            full, full_sec, first, first_sec = evaluate_full_iecnn(model, cfg)
        else:
            model, cfg, ckpt = load_best_baseline(best_path, seed)
            full, full_sec, first, first_sec = evaluate_full_baseline(model, cfg)

        full_rec = {
            "run": run_key,
            "model": model_name,
            "seed": seed,
            "params": rec["params"],
            "steps_completed": rec["train_config"].get("steps_completed"),
            "stop_reason": rec["train_config"].get("stop_reason"),
            "best_step": rec["best_step"],
            "training_best_bpb_256": rec["best_bpb"],
            "training_best_metrics_256": rec["best_metrics"],
            "full_eval_batch_size": FULL_EVAL_BATCH,
            "full_val": full,
            "full_eval_elapsed_sec": full_sec,
            "first256_at_full_eval_batch": first,
            "first256_eval_elapsed_sec": first_sec,
        }
        full_rec_path = os.path.join(records_dir, f"p03_{run_key}.fullval.json")
        save_json(full_rec_path, full_rec)

        runs[run_key] = {
            "model": model_name,
            "seed": seed,
            "bpb_256": float(rec["best_bpb"]),
            "bpb_256_first_at_full_batch": float(first["bpb"]),
            "full_val_bpb": float(full["bpb"]),
            "full_minus_256": float(full["bpb"] - rec["best_bpb"]),
            "first256_batch_minus_training_256": float(first["bpb"] - rec["best_bpb"]),
            "params": int(rec["params"]),
            "best_step": int(rec["best_step"]),
            "steps_completed": int(rec["train_config"].get("steps_completed", 0)),
            "stop_reason": rec["train_config"].get("stop_reason"),
            "wall_sec": wall_sec,
            "train_elapsed_sec": rec.get("train_elapsed_sec"),
            "full_eval_elapsed_sec": full_sec,
            "first256_eval_elapsed_sec": first_sec,
            "bpb_256_per_spot": rec["best_metrics"].get("per_spot_bpb"),
            "full_val_per_spot": full.get("per_spot_bpb"),
            "accuracy_256": rec["best_metrics"].get("accuracy"),
            "accuracy_full": full.get("accuracy"),
        }
        print("P03 run done:", json.dumps(runs[run_key], indent=2), flush=True)


def stats(values):
    vals = [float(v) for v in values]
    mean = sum(vals) / len(vals)
    var = sum((v - mean) ** 2 for v in vals) / (len(vals) - 1) if len(vals) > 1 else 0.0
    return {"values": vals, "mean": mean, "stdev": math.sqrt(var)}


aggregates = {}
for model_name in ("iecnn", "baseline"):
    keys = [f"{model_name}_s{s}" for s in SEEDS]
    aggregates[model_name] = {
        "seeds": SEEDS,
        "bpb_256": stats([runs[k]["bpb_256"] for k in keys]),
        "full_val_bpb": stats([runs[k]["full_val_bpb"] for k in keys]),
        "full_minus_256": stats([runs[k]["full_minus_256"] for k in keys]),
        "full_val_per_spot": [
            stats([runs[k]["full_val_per_spot"][i] for k in keys])
            for i in range(block_size)
        ] if all(runs[k]["full_val_per_spot"] for k in keys) else None,
    }

summary = {
    "prompt": "P03 Measure seed noise",
    "dataset": "enwik8",
    "accelerator": "cuda",
    "device": DEVICE_ARG,
    "device_name": DEVICE_NAME,
    "environment": ENV_INFO,
    "seeds": SEEDS,
    "steps_requested": STEPS,
    "batch_size": BATCH,
    "eval_blocks_requested": EVAL_BLOCKS,
    "full_eval_batch_size": FULL_EVAL_BATCH,
    "pilot_train_bytes": TRAIN_BYTES,
    "pilot_val_bytes": VAL_BYTES,
    "ubm_trained_on_bytes": UBM_BYTES,
    "ubm_vocab": manifest["ubm"]["vocab_size"],
    "ubm_fingerprint": manifest["ubm"]["training_fingerprint"],
    "val_tokens": len(val_tokens),
    "full_val_blocks": full_val_blocks,
    "runs": runs,
    "aggregates": aggregates,
    "total_kernel_sec": time.time() - KERNEL_START,
}
save_json(os.path.join(records_dir, "p03_noise_summary.json"), summary)
save_json(os.path.join(records_dir, "p03_noise_manifest.json"), manifest)
shutil.copy2(ubm_path, os.path.join(records_dir, "p03_noise_ubm.json"))
print(json.dumps(summary, indent=2), flush=True)
print("P03_NOISE_DONE", flush=True)
