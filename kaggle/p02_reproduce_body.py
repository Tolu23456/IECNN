# P02 reproduce the two anchors on Kaggle T4.
# Exact protocol: enwik8 mounted dataset, 200 KB train-only UBM, 10 MB train /
# 500 KB val slices, test never read, batch 32, 5,000 steps, seed 0, lr 0.003,
# warmup 100, 256 eval blocks. Runs z_base_prefix_step + matched baseline.
import glob
import hashlib
import json
import os
import platform
import shutil
import sys

KERNEL_START = time.time()
WORK = "/tmp/iecnn_work/p02_reproduce"
os.makedirs(WORK, exist_ok=True)
os.makedirs("/kaggle/working/results", exist_ok=True)

if not torch.cuda.is_available():
    raise SystemExit("P02 requires a CUDA T4 kernel; no CUDA device visible")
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
SEED = 0
EVAL_BLOCKS = 256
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
manifest["p02_reproduce"] = {
    "purpose": "P02 reproduce frozen G4-open reference anchors on T4",
    "pilot_train_bytes": TRAIN_BYTES,
    "pilot_val_bytes": VAL_BYTES,
    "ubm_trained_on_bytes": UBM_BYTES,
    "test_used": False,
    "pilot_train_sha256": hashlib.sha256(open(train_slice, "rb").read()).hexdigest(),
    "pilot_val_sha256": hashlib.sha256(open(val_slice, "rb").read()).hexdigest(),
    "environment": ENV_INFO,
}
if manifest.get("ubm", {}).get("training_fingerprint") != EXPECTED_UBM_FP:
    raise SystemExit(
        "UBM fingerprint mismatch: "
        + str(manifest.get("ubm", {}).get("training_fingerprint"))
    )
if manifest["ubm"].get("vocab_size") != 543:
    raise SystemExit("UBM vocab mismatch: " + str(manifest["ubm"].get("vocab_size")))

cfg_dir = os.path.join(WORK, "configs")
run_dir = os.path.join(WORK, "runs")
os.makedirs(cfg_dir, exist_ok=True)
os.makedirs(run_dir, exist_ok=True)

ie_cfg_src = os.path.join(ROOT, "configs/g4open/ref_iecnn.json")
base_cfg_src = os.path.join(ROOT, "configs/g4open/ref_baseline.json")
ie_cfg_path = os.path.join(cfg_dir, "ref_iecnn.json")
base_cfg_path = os.path.join(cfg_dir, "ref_baseline.json")
shutil.copy2(ie_cfg_src, ie_cfg_path)
shutil.copy2(base_cfg_src, base_cfg_path)

TIMING = {}
results = {}

ie_out = os.path.join(run_dir, "ref_iecnn.pt")
t_run = time.time()
run([
    sys.executable, "scripts/train_iecnn.py",
    "--config", ie_cfg_path, "--ubm", os.path.join(WORK, "ubm.json"),
    "--train", train_slice, "--val", val_slice,
    "--out", ie_out, "--device", DEVICE_ARG,
    "--steps", str(STEPS), "--batch-size", str(BATCH), "--seed", str(SEED),
], check=True)
TIMING["iecnn_wall_sec"] = time.time() - t_run
ie_rec = json.load(open(ie_out[:-3] + ".metrics.json"))
results["iecnn"] = ie_rec
for suffix in (".metrics.json", ".samples.json"):
    src = ie_out[:-3] + suffix
    if os.path.exists(src):
        shutil.copy2(src, f"/kaggle/working/results/p02_iecnn{suffix}")

base_out = os.path.join(run_dir, "ref_baseline.pt")
t_run = time.time()
run([
    sys.executable, "scripts/train_baseline.py",
    "--config", base_cfg_path, "--ubm", os.path.join(WORK, "ubm.json"),
    "--train", train_slice, "--val", val_slice,
    "--out", base_out, "--device", DEVICE_ARG,
    "--steps", str(STEPS), "--batch-size", str(BATCH), "--seed", str(SEED),
], check=True)
TIMING["baseline_wall_sec"] = time.time() - t_run
base_rec = json.load(open(base_out[:-3] + ".metrics.json"))
results["baseline"] = base_rec
for suffix in (".metrics.json", ".samples.json"):
    src = base_out[:-3] + suffix
    if os.path.exists(src):
        shutil.copy2(src, f"/kaggle/working/results/p02_baseline{suffix}")

ie_bpb = float(ie_rec["best_bpb"])
base_bpb = float(base_rec["best_bpb"])
ie_params = int(ie_rec["params"])
base_params = int(base_rec["params"])
summary = {
    "prompt": "P02 reproduce the two anchors",
    "dataset": "enwik8",
    "accelerator": "cuda",
    "device": DEVICE_ARG,
    "device_name": DEVICE_NAME,
    "environment": ENV_INFO,
    "seed": SEED,
    "steps_requested": STEPS,
    "batch_size": BATCH,
    "eval_blocks": EVAL_BLOCKS,
    "pilot_train_bytes": TRAIN_BYTES,
    "pilot_val_bytes": VAL_BYTES,
    "ubm_trained_on_bytes": UBM_BYTES,
    "ubm_vocab": manifest["ubm"]["vocab_size"],
    "ubm_fingerprint": manifest["ubm"]["training_fingerprint"],
    "iecnn": {
        "bpb": ie_bpb,
        "params": ie_params,
        "wall_sec": TIMING["iecnn_wall_sec"],
        "train_elapsed_sec": ie_rec.get("train_elapsed_sec"),
        "steps_completed": ie_rec["train_config"].get("steps_completed"),
        "stop_reason": ie_rec["train_config"].get("stop_reason"),
        "per_spot_bpb": (ie_rec.get("best_metrics") or {}).get("per_spot_bpb"),
        "per_spot_unary_bpb": (ie_rec.get("best_metrics") or {}).get(
            "per_spot_unary_bpb"),
        "accuracy": (ie_rec.get("best_metrics") or {}).get("accuracy"),
        "settle_rate": (ie_rec.get("best_metrics") or {}).get("settle_rate"),
        "check": {
            "bpb_within_0.03_of_3.2123": abs(ie_bpb - 3.2123) <= 0.03,
            "params_62834": ie_params == 62834,
            "steps_5000": ie_rec["train_config"].get("steps_completed") == STEPS,
        },
    },
    "baseline": {
        "bpb": base_bpb,
        "params": base_params,
        "wall_sec": TIMING["baseline_wall_sec"],
        "train_elapsed_sec": base_rec.get("train_elapsed_sec"),
        "steps_completed": base_rec["train_config"].get("steps_completed"),
        "stop_reason": base_rec["train_config"].get("stop_reason"),
        "per_spot_bpb": (base_rec.get("best_metrics") or {}).get("per_spot_bpb"),
        "accuracy": (base_rec.get("best_metrics") or {}).get("accuracy"),
        "check": {
            "bpb_within_0.03_of_2.9718": abs(base_bpb - 2.9718) <= 0.03,
            "params_64316": base_params == 64316,
            "steps_5000": base_rec["train_config"].get("steps_completed") == STEPS,
        },
    },
    "total_kernel_sec": time.time() - KERNEL_START,
}
checks_pass = all(
    bool(v)
    for model in ("iecnn", "baseline")
    for v in summary[model]["check"].values()
)
summary["passed"] = checks_pass
json.dump(summary, open("/kaggle/working/results/p02_reproduce_summary.json", "w"),
          indent=2)
json.dump(manifest, open("/kaggle/working/results/p02_reproduce_manifest.json", "w"),
          indent=2)
shutil.copy2(os.path.join(WORK, "ubm.json"),
             "/kaggle/working/results/p02_reproduce_ubm.json")
print(json.dumps(summary, indent=2), flush=True)
if not checks_pass:
    print("P02_STOP_MISMATCH", flush=True)
    raise SystemExit("P02 reproduction outside tolerance or params/steps mismatch")
print("P02_REPRODUCE_DONE", flush=True)
