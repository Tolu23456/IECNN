# Longer enwik8 training + prompted generation, hard-capped under 1 hour total.
# Official 90/5/5 MB splits from mounted dataset; train-only UBM on a recorded
# 200 KB sample; 10 MB train / 500 KB val pilot slices; test never read.
import glob, hashlib, json, math, shutil

OVERALL_LIMIT = int(os.environ.get("TRAIN_TOTAL_SECONDS", "3500"))  # < 1h hard cap
KERNEL_START = time.time()
WORK_DEADLINE = KERNEL_START + OVERALL_LIMIT - 120  # reserve time to copy records

WORK = "/tmp/iecnn_work/enwik8"
os.makedirs(WORK, exist_ok=True)
os.makedirs("/kaggle/working/results", exist_ok=True)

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
BATCH = 16
EVAL_BLOCKS = 512
STEPS = int(os.environ.get("ENWIK_STEPS", "40000"))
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
pilot_manifest["long_run"] = {
    "purpose": "longer enwik8 training + prompted outputs under a 1-hour wall-clock cap; still capped slices",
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
for d in range(24, 65, 2):
    for heads in (2, 4, 8):
        if d % heads:
            continue
        for layers in (1, 2, 3):
            for mult in (2, 3, 4):
                ff = d * mult
                pcount = (V + context + 2) * d + layers * (
                    4 * d * d + 9 * d + 2 * d * ff + ff
                )
                score = abs(pcount - ie_params)
                if best is None or score < best[0]:
                    best = (score, d, heads, layers, ff, pcount)
_, bd, bh, bl, bff, bparams = best
print(f"vocab {V}; IECNN params {ie_params}; matched baseline "
      f"d={bd} h={bh} L={bl} ff={bff} params {bparams}", flush=True)

cfg_dir = os.path.join(WORK, "configs")
run_dir = os.path.join(WORK, "runs")
os.makedirs(cfg_dir, exist_ok=True)
os.makedirs(run_dir, exist_ok=True)
device = "cuda" if torch.cuda.is_available() else "cpu"
print("device:", device, flush=True)

generation = {
    "prompts": PROMPTS,
    "max_new_tokens": 96,
    "temperatures": [0.0, 0.7],
    "seed": 0,
}
train_common = dict(
    batch_size=BATCH, steps=STEPS, lr=0.003, warmup=100,
    log_every=500, eval_every=2000, eval_blocks=EVAL_BLOCKS,
    seed=0, max_seconds=None,
)

ie_config = {
    "model": dict(base_cfg["model"]),
    "loss": dict(base_cfg["loss"]),
    "train": dict(train_common),
    "generation": generation,
}
ie_cfg_path = os.path.join(cfg_dir, "iecnn_long.json")
json.dump(ie_config, open(ie_cfg_path, "w"), indent=2)
baseline_config = {
    "model": {
        "embed_dim": bd, "num_heads": bh, "num_layers": bl,
        "dim_feedforward": bff, "context_length": context,
        "dropout": 0.0, "tie_embeddings": True, "seed": 0,
    },
    "train": {
        "prefix_window": base_cfg["model"]["prefix_window"],
        "block_size": base_cfg["model"]["block_size"],
        **{k: v for k, v in train_common.items() if k != "max_seconds"},
    },
    "generation": generation,
}
base_cfg_path = os.path.join(cfg_dir, "baseline_long.json")
json.dump(baseline_config, open(base_cfg_path, "w"), indent=2)

TIMING = {}
results = {}


def remaining_train_budget(cap_s):
    left = WORK_DEADLINE - time.time()
    return max(10.0, min(float(cap_s), left * 0.85))


# --- 1. Train IECNN (full model) with a hard wall-clock cap -----------------
ie_seconds = remaining_train_budget(2400.0)
ie_out = os.path.join(run_dir, "iecnn_long.pt")
t_run = time.time()
run([
    sys.executable, "scripts/train_iecnn.py",
    "--config", ie_cfg_path, "--ubm", os.path.join(WORK, "ubm.json"),
    "--train", train_slice, "--val", pilot_val,
    "--out", ie_out, "--device", device,
    "--max-seconds", f"{ie_seconds:.1f}",
], check=True)
TIMING["iecnn_wall_sec"] = time.time() - t_run
ie_rec_path = ie_out[:-3] + ".metrics.json"
ie_rec = json.load(open(ie_rec_path))
results["iecnn"] = ie_rec
for suffix in (".metrics.json", ".samples.json"):
    src = ie_out[:-3] + suffix
    if os.path.exists(src):
        shutil.copy2(src, f"/kaggle/working/results/enwik8_long_iecnn{suffix}")

# --- 2. Train matched baseline for the same completed steps -----------------
ie_steps_done = int(ie_rec["train_config"]["steps_completed"])
base_seconds = remaining_train_budget(900.0)
base_out = os.path.join(run_dir, "baseline_long.pt")
t_run = time.time()
run([
    sys.executable, "scripts/train_baseline.py",
    "--config", base_cfg_path, "--ubm", os.path.join(WORK, "ubm.json"),
    "--train", train_slice, "--val", pilot_val,
    "--out", base_out, "--device", device,
    "--steps", str(ie_steps_done),
    "--max-seconds", f"{base_seconds:.1f}",
], check=True)
TIMING["baseline_wall_sec"] = time.time() - t_run
base_rec_path = base_out[:-3] + ".metrics.json"
base_rec = json.load(open(base_rec_path))
results["baseline"] = base_rec
for suffix in (".metrics.json", ".samples.json"):
    src = base_out[:-3] + suffix
    if os.path.exists(src):
        shutil.copy2(src, f"/kaggle/working/results/enwik8_long_baseline{suffix}")

summary = {
    "dataset": "enwik8",
    "split": "train 0..90MB, val 90..95MB (capped slices recorded); test never read",
    "device": device,
    "seed": 0,
    "requested_steps": STEPS,
    "iecnn_steps_completed": ie_steps_done,
    "baseline_steps_completed": int(base_rec["train_config"]["steps_completed"]),
    "equal_steps": ie_steps_done == int(base_rec["train_config"]["steps_completed"]),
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
        "iecnn_train_sec": TIMING["iecnn_wall_sec"],
        "baseline_train_sec": TIMING["baseline_wall_sec"],
        "total_kernel_sec": time.time() - KERNEL_START,
        "overall_limit_sec": OVERALL_LIMIT,
        "iecnn_max_seconds": ie_seconds,
        "baseline_max_seconds": base_seconds,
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
            "samples_path": rec.get("samples_path"),
        }
        for name, rec in results.items()
    },
    "prompts": PROMPTS,
}
json.dump(summary, open("/kaggle/working/results/enwik8_long_summary.json", "w"), indent=2)
shutil.copy2(os.path.join(WORK, "manifest.json"), "/kaggle/working/results/enwik8_long_manifest.json")
json.dump(pilot_manifest, open("/kaggle/working/results/enwik8_long_pilot_manifest.json", "w"), indent=2)
shutil.copy2(os.path.join(WORK, "ubm.json"), "/kaggle/working/results/enwik8_long_ubm.json")
print(json.dumps(summary, indent=2), flush=True)
print("ENWIK8_LONG_DONE", flush=True)
