# Unconstrained dot-based IECNN hybrid diagnostic (experiment branch only):
# keeps dots, workspace writes/coverage, settlement/freezing and chain/prefix
# factors while adding a causal attention residual over prefix tokens +
# already observed targets (RMSNorm/RoPE, tied to the dots' embeddings).
# Compares parameter-matched hybrid splits against strict IECNN reference and
# the matched causal Transformer baseline on the documented enwik8 protocol.
import copy, glob, hashlib, json, os, shutil

KERNEL_START = time.time()
TOTAL_LIMIT = int(os.environ.get("DIAG_TOTAL_SECONDS", "1800"))
WORK_DEADLINE = KERNEL_START + TOTAL_LIMIT - 90
WORK = "/tmp/iecnn_work/enwik8_gpu_hybrid"
os.makedirs(WORK, exist_ok=True)
os.makedirs("/kaggle/working/results", exist_ok=True)

if os.environ.get("DIAG_DEVICE", "").lower() == "cpu":
    ACCEL = "cpu"
    DEVICE = torch.device("cpu")
    DEVICE_NAME = "cpu"
    DEVICE_ARG = "cpu"
    print("device: cpu", "torch", torch.__version__, flush=True)
elif torch.cuda.is_available():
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
        raise SystemExit(f"diagnostic requires CUDA GPU or PyTorch/XLA TPU: {exc}")
    ACCEL = "tpu"
    DEVICE = torch.device(xm.xla_device())
    DEVICE_NAME = f"TPU/XLA global_devices={xr.global_device_count()}"
    DEVICE_ARG = "tpu"
    print("device:", DEVICE_NAME, "torch", torch.__version__,
          "torch_xla", getattr(torch_xla, "__version__", "?"), flush=True)

from iecnn.devices import resolve_device, synchronize  # noqa: E402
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
STEPS = int(os.environ.get("DIAG_STEPS", "2000"))
BATCH = int(os.environ.get("DIAG_BATCH", "32"))
EVAL_BLOCKS = int(os.environ.get("DIAG_EVAL_BLOCKS", "512"))
SEED = int(os.environ.get("DIAG_SEED", "0"))
VARIANT_CAP = float(os.environ.get("DIAG_VARIANT_SECONDS", "300"))
PROMPTS = [
    "<page>\n    <title>Anarchism</title>\n",
    "The history of the ",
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


pilot_val = os.path.join(WORK, "diag_val.bin")
train_slice = os.path.join(WORK, "diag_train.bin")
_head(os.path.join(WORK, "val.bin"), pilot_val, VAL_BYTES)
_head(os.path.join(WORK, "train.bin"), train_slice, TRAIN_BYTES)
manifest = json.load(open(os.path.join(WORK, "manifest.json")))
manifest["gpu_hybrid_run"] = {
    "purpose": "unconstrained dot-based IECNN hybrid diagnostic",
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
demon = torch.Generator().manual_seed(0)
probe_a = torch.randn((512, 512), generator=demon).to(DEVICE)
probe_b = torch.randn((512, 512), generator=demon).to(DEVICE)
t0 = time.time()
for _ in range(50):
    _ = torch.matmul(probe_a, probe_b)
synchronize(DEVICE)
print("accelerator_matmul_probe_sec", round(time.time() - t0, 4), flush=True)

train_common = dict(
    batch_size=BATCH, steps=STEPS, lr=0.003, warmup=100,
    log_every=200, eval_every=500, eval_blocks=EVAL_BLOCKS,
    seed=SEED, max_seconds=None,
)
generation = {
    "prompts": PROMPTS, "max_new_tokens": 64,
    "temperatures": [0.0, 0.7], "seed": SEED,
}


def make_ie_cfg(name, model_overrides, loss_overrides=None, train_overrides=None):
    cfg = copy.deepcopy(base_cfg)
    cfg["model"].update(model_overrides)
    if loss_overrides:
        cfg["loss"].update(loss_overrides)
    cfg["train"] = dict(train_common)
    if train_overrides:
        cfg["train"].update(train_overrides)
    cfg["generation"] = generation
    path = os.path.join(cfg_dir, f"diag_{name}.json")
    json.dump(cfg, open(path, "w"), indent=2)
    return path


variants = [
    # Parameter-matched hybrid splits (all <= 64,316 params):
    # name -> overrides.; all use chain_attn=True, chain_lags=0, same base loss.
    ("h_e36_H40_2L72_scan", {
        "joint_mode": "chain", "chain_lags": 0, "chain_recurrent": False,
        "chain_attn": True, "chain_attn_layers": 2, "chain_attn_heads": 2,
        "chain_attn_ff": 72, "prefix_recurrent": True, "prefix_scan_hidden": 36,
        "num_dots": 1, "writes_per_dot": 4, "embed_dim": 36,
        "hidden_dim": 40, "focus_dim": 0,
    }, {"claim": 0.25}),
    ("h_e36_H40_2L100_noscan", {
        "joint_mode": "chain", "chain_lags": 0, "chain_recurrent": False,
        "chain_attn": True, "chain_attn_layers": 2, "chain_attn_heads": 2,
        "chain_attn_ff": 100, "prefix_recurrent": False,
        "num_dots": 1, "writes_per_dot": 4, "embed_dim": 36,
        "hidden_dim": 40, "focus_dim": 0,
    }, {"claim": 0.25}),
    ("h_e36_H44_1L192_scan", {
        "joint_mode": "chain", "chain_lags": 0, "chain_recurrent": False,
        "chain_attn": True, "chain_attn_layers": 1, "chain_attn_heads": 2,
        "chain_attn_ff": 192, "prefix_recurrent": True, "prefix_scan_hidden": 36,
        "num_dots": 1, "writes_per_dot": 4, "embed_dim": 36,
        "hidden_dim": 44, "focus_dim": 0,
    }, {"claim": 0.25}),
    ("h_e36_H36_2L88_scan", {
        "joint_mode": "chain", "chain_lags": 0, "chain_recurrent": False,
        "chain_attn": True, "chain_attn_layers": 2, "chain_attn_heads": 2,
        "chain_attn_ff": 88, "prefix_recurrent": True, "prefix_scan_hidden": 36,
        "num_dots": 1, "writes_per_dot": 4, "embed_dim": 36,
        "hidden_dim": 36, "focus_dim": 0,
    }, {"claim": 0.25}),
    ("h_e40_H32_2L72_h4_noscan", {
        "joint_mode": "chain", "chain_lags": 0, "chain_recurrent": False,
        "chain_attn": True, "chain_attn_layers": 2, "chain_attn_heads": 4,
        "chain_attn_ff": 72, "prefix_recurrent": False,
        "num_dots": 1, "writes_per_dot": 4, "embed_dim": 40,
        "hidden_dim": 32, "focus_dim": 0,
    }, {"claim": 0.25}),
    ("h_e32_H40_3L64_scan", {
        "joint_mode": "chain", "chain_lags": 0, "chain_recurrent": False,
        "chain_attn": True, "chain_attn_layers": 3, "chain_attn_heads": 2,
        "chain_attn_ff": 64, "prefix_recurrent": True, "prefix_scan_hidden": 32,
        "num_dots": 1, "writes_per_dot": 4, "embed_dim": 32,
        "hidden_dim": 40, "focus_dim": 0,
    }, {"claim": 0.25}),
    ("h_e24_H48_3L176_scan", {
        "joint_mode": "chain", "chain_lags": 0, "chain_recurrent": False,
        "chain_attn": True, "chain_attn_layers": 3, "chain_attn_heads": 2,
        "chain_attn_ff": 176, "prefix_recurrent": True, "prefix_scan_hidden": 24,
        "num_dots": 1, "writes_per_dot": 4, "embed_dim": 24,
        "hidden_dim": 48, "focus_dim": 0,
    }, {"claim": 0.25}),
    ("h_e28_H40_3L120_scan", {
        "joint_mode": "chain", "chain_lags": 0, "chain_recurrent": False,
        "chain_attn": True, "chain_attn_layers": 3, "chain_attn_heads": 2,
        "chain_attn_ff": 120, "prefix_recurrent": True, "prefix_scan_hidden": 28,
        "num_dots": 1, "writes_per_dot": 4, "embed_dim": 28,
        "hidden_dim": 40, "focus_dim": 0,
    }, {"claim": 0.25}),
    # Strict-G4 reference on the exact same kernel/data/manifest.
    ("z_strict_ref", {
        "joint_mode": "chain", "chain_lags": 1, "chain_recurrent": True,
        "chain_hidden": 48, "prefix_recurrent": True, "prefix_scan_hidden": 36,
        "chain_prefix_step": True, "num_dots": 1, "writes_per_dot": 4,
        "embed_dim": 36, "hidden_dim": 48, "focus_dim": 0,
    }, {"claim": 0.25}),
]
want = [s.strip() for s in os.environ.get("DIAG_VARIANTS", "").split(",") if s.strip()]
if want:
    variants = [v for v in variants if v[0] in want]
    if not variants:
        raise SystemExit(f"DIAG_VARIANTS={want} selected no known variants")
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
base_cfg_path = os.path.join(cfg_dir, "diag_baseline.json")
json.dump(baseline_config, open(base_cfg_path, "w"), indent=2)

TIMING = {}
results = {}
for variant in variants:
    name, overrides, loss_overrides = variant[:3]
    train_overrides = variant[3] if len(variant) > 3 else None
    cfg_path = make_ie_cfg(name, overrides, loss_overrides, train_overrides)
    _cfg_dict = json.load(open(cfg_path))["model"]
    _n_params = sum(
        p.numel()
        for p in IECNN(IECNNConfig(vocab_size=V, **_cfg_dict)).parameters()
    )
    if _n_params > 64316:
        raise SystemExit(
            f"variant {name} has {_n_params} params > matched budget 64316"
        )
    print(f"variant {name}: {_n_params} params (<= 64316)", flush=True)
    out = os.path.join(run_dir, f"{name}.pt")
    left = max(20.0, WORK_DEADLINE - time.time())
    cap = min(VARIANT_CAP, left * 0.8)
    t_run = time.time()
    run([
        sys.executable, "scripts/train_iecnn.py",
        "--config", cfg_path, "--ubm", os.path.join(WORK, "ubm.json"),
        "--train", train_slice, "--val", pilot_val,
        "--out", out, "--device", DEVICE_ARG,
        "--steps", str(STEPS), "--batch-size", str(BATCH), "--seed", str(SEED),
        "--max-seconds", f"{cap:.1f}",
    ], check=True)
    TIMING[name] = time.time() - t_run
    rec = json.load(open(out[:-3] + ".metrics.json"))
    results[name] = rec
    for suffix in (".metrics.json", ".samples.json"):
        src = out[:-3] + suffix
        if os.path.exists(src):
            shutil.copy2(src, f"/kaggle/working/results/gpu_hybrid_{name}{suffix}")

run_baseline = (not want) or ("baseline" in want)
if run_baseline:
    base_out = os.path.join(run_dir, "baseline.pt")
    left = max(20.0, WORK_DEADLINE - time.time())
    cap = min(VARIANT_CAP, left * 0.8)
    t_run = time.time()
    run([
        sys.executable, "scripts/train_baseline.py",
        "--config", base_cfg_path, "--ubm", os.path.join(WORK, "ubm.json"),
        "--train", train_slice, "--val", pilot_val,
        "--out", base_out, "--device", DEVICE_ARG,
        "--steps", str(STEPS), "--batch-size", str(BATCH), "--seed", str(SEED),
        "--max-seconds", f"{cap:.1f}",
    ], check=True)
    TIMING["baseline"] = time.time() - t_run
    base_rec = json.load(open(base_out[:-3] + ".metrics.json"))
    results["baseline"] = base_rec
    for suffix in (".metrics.json", ".samples.json"):
        src = base_out[:-3] + suffix
        if os.path.exists(src):
            shutil.copy2(src, f"/kaggle/working/results/gpu_hybrid_baseline{suffix}")

summary = {
    "dataset": "enwik8",
    "accelerator": ACCEL,
    "device": DEVICE_ARG,
    "device_str": str(DEVICE),
    "device_name": DEVICE_NAME,
    "torch": torch.__version__,
    "seed": SEED,
    "steps_requested": STEPS,
    "batch_size": BATCH,
    "eval_blocks": EVAL_BLOCKS,
    "variant_cap_seconds": VARIANT_CAP,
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
    "variants": {
        name: {
            "best_bpb": rec["best_bpb"],
            "best_step": rec.get("best_step"),
            "params": rec["params"],
            "elapsed_sec": rec.get("elapsed_sec"),
            "steps_completed": rec["train_config"].get("steps_completed"),
            "stop_reason": rec["train_config"].get("stop_reason"),
            "wall_sec": TIMING.get(name),
            "settle_rate": (rec.get("best_metrics") or {}).get("settle_rate"),
            "mean_rounds": (rec.get("best_metrics") or {}).get("mean_rounds"),
            "accuracy": (rec.get("best_metrics") or {}).get("accuracy"),
            "unary_bpb": (rec.get("best_metrics") or {}).get("unary_bpb"),
            "bits_per_token": (rec.get("best_metrics") or {}).get("bits_per_token"),
            "unary_bits_per_token": (rec.get("best_metrics") or {}).get(
                "unary_bits_per_token"),
            "per_spot_bpb": (rec.get("best_metrics") or {}).get("per_spot_bpb"),
            "per_spot_unary_bpb": (rec.get("best_metrics") or {}).get(
                "per_spot_unary_bpb"),
            "mean_belief_entropy": (rec.get("best_metrics") or {}).get(
                "mean_belief_entropy"),
            "mean_belief_maxprob": (rec.get("best_metrics") or {}).get(
                "mean_belief_maxprob"),
            "per_spot_belief_entropy": (rec.get("best_metrics") or {}).get(
                "per_spot_belief_entropy"),
            "claims_per_block_per_dot": (rec.get("best_metrics") or {}).get(
                "claims_per_block_per_dot"),
            "loss_config": rec.get("loss_config"),
            "lr": (rec.get("train_config") or {}).get("lr"),
            "model_config": rec.get("model_config"),
        }
        for name, rec in results.items()
    },
    "total_kernel_sec": time.time() - KERNEL_START,
}
json.dump(summary, open("/kaggle/working/results/gpu_hybrid_summary.json", "w"), indent=2)
json.dump(manifest, open("/kaggle/working/results/gpu_hybrid_pilot_manifest.json", "w"), indent=2)
shutil.copy2(os.path.join(WORK, "ubm.json"), "/kaggle/working/results/gpu_hybrid_ubm.json")
print(json.dumps(summary, indent=2), flush=True)
print("GPU_DIAG_DONE", flush=True)
