# Accelerator enwik8 training + prompted generation under a hard < 1 hour cap.
# Works on CUDA GPU or PyTorch/XLA TPU. Includes the revised IECNN
# (order-aware prefix, m=1 writes, tuned settlement, rebalanced capacity,
# vectorized training) and a parameter-matched causal Transformer evaluated
# at equal steps/tokens and at equal wall-clock compute.
import copy, glob, hashlib, json, math, os, shutil

OVERALL_LIMIT = int(os.environ.get("TRAIN_TOTAL_SECONDS", "3500"))  # < 1h hard cap
KERNEL_START = time.time()
WORK_DEADLINE = KERNEL_START + OVERALL_LIMIT - 120
WORK = "/tmp/iecnn_work/enwik8_gpu_long"
os.makedirs(WORK, exist_ok=True)
os.makedirs("/kaggle/working/results", exist_ok=True)

if torch.cuda.is_available():
    ACCEL = "cuda"
    DEVICE = torch.device("cuda")
    DEVICE_NAME = torch.cuda.get_device_name(0)
    DEVICE_ARG = "cuda"
    print("device:", DEVICE_NAME, "torch", torch.__version__, flush=True)
else:
    try:
        import torch_xla
        import torch_xla.core.xla_model as xm
        import torch_xla.runtime as xr
    except Exception as exc:  # noqa: BLE001
        raise SystemExit(f"training requires CUDA GPU or PyTorch/XLA TPU: {exc}")
    ACCEL = "tpu"
    DEVICE = torch.device(xm.xla_device())
    DEVICE_NAME = f"TPU/XLA global_devices={xr.global_device_count()}"
    DEVICE_ARG = "tpu"
    print("device:", DEVICE_NAME, "torch", torch.__version__,
          "torch_xla", getattr(torch_xla, "__version__", "?"), flush=True)

from iecnn.devices import resolve_device  # noqa: E402
DEVICE = resolve_device(DEVICE_ARG)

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
BATCH = int(os.environ.get("ENWIK_BATCH", "32"))
EVAL_BLOCKS = 512
STEPS = int(os.environ.get("ENWIK_STEPS", "40000"))
SEED = 0
PROMPTS = [
    "<page>\n    <title>",
    "<page>\n    <title>Anarchism</title>\n",
    "\n\n'''",
    "The history of the ",
    "[[Category:",
]

run([
    sys.executable, "scripts/prepare_enwik8.py",
    "--input", raw_path, "--out-dir", WORK,
    "--ubm-train-bytes", str(UBM_BYTES),
    "--max-compounds", "32", "--max-len", "6", "--min-occ", "3", "--mu", "2.0",
], check=True)


def _head(src, dst, n):
    with open(src, "rb") as f, open(dst, "wb") as g:
        g.write(f.read(n))


pilot_train = os.path.join(WORK, "train.bin")
pilot_val = os.path.join(WORK, "pilot_val.bin")
_head(os.path.join(WORK, "val.bin"), pilot_val, VAL_BYTES)
train_slice = os.path.join(WORK, "pilot_train.bin")
_head(os.path.join(WORK, "train.bin"), train_slice, TRAIN_BYTES)
pilot_manifest = json.load(open(os.path.join(WORK, "manifest.json")))
pilot_manifest["gpu_long_run"] = {
    "purpose": "GPU enwik8 training + prompted outputs under a <1h wall-clock cap; capped slices",
    "pilot_train_bytes": TRAIN_BYTES,
    "pilot_val_bytes": VAL_BYTES,
    "ubm_trained_on_bytes": UBM_BYTES,
    "test_used": False,
    "pilot_train_sha256": hashlib.sha256(open(train_slice, "rb").read()).hexdigest(),
    "pilot_val_sha256": hashlib.sha256(open(pilot_val, "rb").read()).hexdigest(),
}

from iecnn.ubm import UBM  # noqa: E402
from iecnn.torch_model import IECNN, IECNNConfig  # noqa: E402

ubm = UBM.load(os.path.join(WORK, "ubm.json"))
V = ubm.vocab_size
base_cfg = json.load(open(os.path.join(ROOT, "configs/v0_tiny.json")))
ie_cfg = IECNNConfig(vocab_size=V, **base_cfg["model"])
ie_params = sum(p.numel() for p in IECNN(ie_cfg).parameters())
context = base_cfg["model"]["prefix_window"] + base_cfg["model"]["block_size"] - 1

best = None
for d in range(24, 73):
    for heads in (2, 4, 8):
        if d % heads:
            continue
        for layers in (1, 2, 3):
            base = (V + context + 2) * d + layers * (4 * d * d + 9 * d)
            ff_term = layers * (2 * d + 1)
            if base >= ie_params:
                continue
            ff = int(round((ie_params - base) / ff_term))
            if ff < max(16, d // 2) or ff > 6 * d:
                continue
            pcount = base + ff_term * ff
            score = abs(pcount - ie_params)
            if best is None or score < best[0]:
                best = (score, d, heads, layers, ff, pcount)
if best is None:
    raise SystemExit("could not find matched baseline config")
_, bd, bh, bl, bff, bparams = best
print(f"vocab {V}; IECNN params {ie_params}; matched baseline "
      f"d={bd} h={bh} L={bl} ff={bff} params {bparams}", flush=True)

cfg_dir = os.path.join(WORK, "configs")
run_dir = os.path.join(WORK, "runs")
os.makedirs(cfg_dir, exist_ok=True)
os.makedirs(run_dir, exist_ok=True)

generation = {
    "prompts": PROMPTS, "max_new_tokens": 96,
    "temperatures": [0.0, 0.7], "seed": SEED,
}
train_common = dict(
    batch_size=BATCH, steps=STEPS, lr=0.003, warmup=100,
    log_every=1000, eval_every=2000, eval_blocks=EVAL_BLOCKS,
    seed=SEED, max_seconds=None,
)
ie_config = {
    "model": dict(base_cfg["model"]),
    "loss": dict(base_cfg["loss"]),
    "train": dict(train_common),
    "generation": generation,
}
ie_cfg_path = os.path.join(cfg_dir, "iecnn_gpu_long.json")
json.dump(ie_config, open(ie_cfg_path, "w"), indent=2)
baseline_config = {
    "model": {
        "embed_dim": bd, "num_heads": bh, "num_layers": bl,
        "dim_feedforward": bff, "context_length": context,
        "dropout": 0.0, "tie_embeddings": True, "seed": SEED,
    },
    "train": {
        "prefix_window": base_cfg["model"]["prefix_window"],
        "block_size": base_cfg["model"]["block_size"],
        **{k: v for k, v in train_common.items() if k != "max_seconds"},
    },
    "generation": generation,
}
base_cfg_path = os.path.join(cfg_dir, "baseline_gpu_long.json")
json.dump(baseline_config, open(base_cfg_path, "w"), indent=2)

TIMING = {}
results = {}


def remaining():
    return max(1.0, WORK_DEADLINE - time.time())


# --- 1. Target IECNN with room reserved for baseline comparisons ------------
ie_seconds = max(30.0, min(1400.0, remaining() * 0.42))
ie_out = os.path.join(run_dir, "iecnn_long.pt")
t_run = time.time()
run([
    sys.executable, "scripts/train_iecnn.py",
    "--config", ie_cfg_path, "--ubm", os.path.join(WORK, "ubm.json"),
    "--train", train_slice, "--val", pilot_val,
    "--out", ie_out, "--device", DEVICE_ARG,
    "--steps", str(STEPS), "--batch-size", str(BATCH), "--seed", str(SEED),
    "--max-seconds", f"{ie_seconds:.1f}",
], check=True)
TIMING["iecnn_wall_sec"] = time.time() - t_run
ie_rec_path = ie_out[:-3] + ".metrics.json"
ie_rec = json.load(open(ie_rec_path))
results["iecnn"] = ie_rec
for suffix in (".metrics.json", ".samples.json"):
    src = ie_out[:-3] + suffix
    if os.path.exists(src):
        shutil.copy2(src, f"/kaggle/working/results/enwik8_gpu_iecnn{suffix}")

# --- 2. Matched baseline at equal steps/tokens ------------------------------
ie_steps_done = int(ie_rec["train_config"]["steps_completed"])
base_seconds = max(30.0, min(600.0, remaining() * 0.35))
base_out = os.path.join(run_dir, "baseline_eqsteps.pt")
t_run = time.time()
run([
    sys.executable, "scripts/train_baseline.py",
    "--config", base_cfg_path, "--ubm", os.path.join(WORK, "ubm.json"),
    "--train", train_slice, "--val", pilot_val,
    "--out", base_out, "--device", DEVICE_ARG,
    "--steps", str(ie_steps_done), "--batch-size", str(BATCH), "--seed", str(SEED),
    "--max-seconds", f"{base_seconds:.1f}",
], check=True)
TIMING["baseline_eqsteps_wall_sec"] = time.time() - t_run
base_rec = json.load(open(base_out[:-3] + ".metrics.json"))
results["baseline_eqsteps"] = base_rec
for suffix in (".metrics.json", ".samples.json"):
    src = base_out[:-3] + suffix
    if os.path.exists(src):
        shutil.copy2(src, f"/kaggle/working/results/enwik8_gpu_baseline_eqsteps{suffix}")

# --- 3. Matched baseline at equal wall-clock compute ------------------------
eq_compute_target = min(TIMING["iecnn_wall_sec"], max(0.0, remaining() - 45.0))
eq_compute_done = False
eq_compute_steps = 0
if eq_compute_target >= 10.0:
    base_eq_out = os.path.join(run_dir, "baseline_eqcompute.pt")
    t_run = time.time()
    run([
        sys.executable, "scripts/train_baseline.py",
        "--config", base_cfg_path, "--ubm", os.path.join(WORK, "ubm.json"),
        "--train", train_slice, "--val", pilot_val,
        "--out", base_eq_out, "--device", DEVICE_ARG,
        "--steps", "10000000", "--batch-size", str(BATCH), "--seed", str(SEED),
        "--max-seconds", f"{eq_compute_target:.1f}",
    ], check=True)
    TIMING["baseline_eqcompute_wall_sec"] = time.time() - t_run
    base_eq_rec = json.load(open(base_eq_out[:-3] + ".metrics.json"))
    results["baseline_eqcompute"] = base_eq_rec
    eq_compute_done = True
    eq_compute_steps = int(base_eq_rec["train_config"]["steps_completed"])
    for suffix in (".metrics.json", ".samples.json"):
        src = base_eq_out[:-3] + suffix
        if os.path.exists(src):
            shutil.copy2(src, f"/kaggle/working/results/enwik8_gpu_baseline_eqcompute{suffix}")
else:
    TIMING["baseline_eqcompute_wall_sec"] = 0.0
    print("skipped equal-compute baseline: insufficient remaining wall-clock", flush=True)

summary = {
    "dataset": "enwik8",
    "split": "official 90/5/5 MB splits; capped train/val slices recorded; test never read",
    "accelerator": ACCEL,
    "device": DEVICE_ARG,
    "device_str": str(DEVICE),
    "device_name": DEVICE_NAME,
    "torch": torch.__version__,
    "seed": SEED,
    "requested_steps": STEPS,
    "iecnn_steps_completed": ie_steps_done,
    "baseline_eqsteps_steps_completed": int(base_rec["train_config"]["steps_completed"]),
    "equal_steps": ie_steps_done == int(base_rec["train_config"]["steps_completed"]),
    "equal_compute_target_sec": eq_compute_target,
    "baseline_eqcompute_done": eq_compute_done,
    "baseline_eqcompute_steps_completed": eq_compute_steps,
    "batch_size": BATCH,
    "eval_blocks": EVAL_BLOCKS,
    "pilot_train_bytes": TRAIN_BYTES,
    "pilot_val_bytes": VAL_BYTES,
    "ubm_trained_on_bytes": UBM_BYTES,
    "ubm_vocab": V,
    "ubm_fingerprint": ubm.training_fingerprint,
    "iecnn_params": ie_params,
    "baseline_params": bparams,
    "baseline_config": {
        "embed_dim": bd, "num_heads": bh, "num_layers": bl, "dim_feedforward": bff,
    },
    "wall_clock": {
        **TIMING,
        "total_kernel_sec": time.time() - KERNEL_START,
        "overall_limit_sec": OVERALL_LIMIT,
        "iecnn_max_seconds": ie_seconds,
        "baseline_eqsteps_max_seconds": base_seconds,
        "baseline_eqcompute_max_seconds": eq_compute_target,
    },
    "results": {
        name: {
            "best_bpb": rec["best_bpb"],
            "best_step": rec.get("best_step"),
            "params": rec["params"],
            "elapsed_sec": rec.get("elapsed_sec"),
            "steps_completed": rec["train_config"].get("steps_completed"),
            "stop_reason": rec["train_config"].get("stop_reason"),
            "best_settle_rate": (rec.get("best_metrics") or {}).get("settle_rate"),
            "best_mean_rounds": (rec.get("best_metrics") or {}).get("mean_rounds"),
            "accuracy": (rec.get("best_metrics") or {}).get("accuracy"),
            "bits_per_token": (rec.get("best_metrics") or {}).get("bits_per_token"),
            "claims_per_block_per_dot": (rec.get("best_metrics") or {}).get(
                "claims_per_block_per_dot"),
            "samples_path": rec.get("samples_path"),
        }
        for name, rec in results.items()
    },
    "prompts": PROMPTS,
}
json.dump(summary, open("/kaggle/working/results/enwik8_gpu_long_summary.json", "w"), indent=2)
shutil.copy2(os.path.join(WORK, "manifest.json"), "/kaggle/working/results/enwik8_gpu_long_manifest.json")
json.dump(pilot_manifest, open("/kaggle/working/results/enwik8_gpu_long_pilot_manifest.json", "w"), indent=2)
shutil.copy2(os.path.join(WORK, "ubm.json"), "/kaggle/working/results/enwik8_gpu_long_ubm.json")
print(json.dumps(summary, indent=2), flush=True)
print("ENWIK8_GPU_LONG_DONE", flush=True)
