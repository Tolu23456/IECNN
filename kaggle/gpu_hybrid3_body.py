# Unconstrained dot-based IECNN hybrid GPU3: seed confirmation, claim-loss
# sweep, matched-budget multi-dot probe and equal-wall-clock baseline.
# Experiment branch only; keeps dots, workspace writes/coverage, settlement,
# prefix and chain/prefix-spot equations while adding the causal attention
# residual over prefix + observed targets (never receives targets in forward).
import copy, glob, hashlib, json, os, shutil, statistics

KERNEL_START = time.time()
TOTAL_LIMIT = int(os.environ.get("DIAG_TOTAL_SECONDS", "7200"))
WORK_DEADLINE = KERNEL_START + TOTAL_LIMIT - 90
WORK = "/tmp/iecnn_work/enwik8_gpu_hybrid3"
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
STEPS = int(os.environ.get("DIAG_STEPS", "5000"))
BATCH = int(os.environ.get("DIAG_BATCH", "32"))
EVAL_BLOCKS = int(os.environ.get("DIAG_EVAL_BLOCKS", "256"))
VARIANT_CAP = float(os.environ.get("DIAG_VARIANT_SECONDS", "450"))
EQUAL_STEPS = int(os.environ.get("DIAG_EQUAL_STEPS", "100000"))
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
    "purpose": "unconstrained dot-based IECNN hybrid GPU3 seed/claim/equal-compute diagnostic",
    "pilot_train_bytes": TRAIN_BYTES,
    "pilot_val_bytes": VAL_BYTES,
    "ubm_trained_on_bytes": UBM_BYTES,
    "test_used": False,
    "pilot_train_sha256": hashlib.sha256(open(train_slice, "rb").read()).hexdigest(),
    "pilot_val_sha256": hashlib.sha256(open(pilot_val, "rb").read()).hexdigest(),
}

from iecnn.ubm import UBM  # noqa: E402
from iecnn.torch_model import IECNN, IECNNConfig  # noqa: E402
from iecnn.baseline import BaselineTransformer, TransformerConfig  # noqa: E402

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
    seed=0, max_seconds=None,
)
generation = {
    "prompts": PROMPTS, "max_new_tokens": 64,
    "temperatures": [0.0, 0.7], "seed": 0,
}


def make_ie_cfg(name, model_overrides, loss_overrides, seed, train_overrides=None):
    cfg = copy.deepcopy(base_cfg)
    cfg["model"].update(model_overrides)
    cfg["model"]["seed"] = int(seed)
    if loss_overrides:
        cfg["loss"].update(loss_overrides)
    cfg["train"] = dict(train_common)
    cfg["train"]["seed"] = int(seed)
    if train_overrides:
        cfg["train"].update(train_overrides)
    cfg["generation"] = copy.deepcopy(generation)
    cfg["generation"]["seed"] = int(seed)
    path = os.path.join(cfg_dir, f"diag_{name}_s{seed}.json")
    json.dump(cfg, open(path, "w"), indent=2)
    return path


def make_baseline_config(seed):
    cfg = {
        "model": {
            "embed_dim": bd, "num_heads": bh, "num_layers": bl,
            "dim_feedforward": bff, "context_length": context,
            "dropout": 0.0, "tie_embeddings": True, "seed": int(seed),
        },
        "train": {
            "prefix_window": base_cfg["model"]["prefix_window"],
            "block_size": base_cfg["model"]["block_size"],
            **{k: v for k, v in train_common.items() if k != "max_seconds"},
            "seed": int(seed),
        },
        "generation": {
            "prompts": PROMPTS, "max_new_tokens": 64,
            "temperatures": [0.0, 0.7], "seed": int(seed),
        },
    }
    path = os.path.join(cfg_dir, f"diag_baseline_s{seed}.json")
    json.dump(cfg, open(path, "w"), indent=2)
    return path


COMMON_MODEL = {
    "joint_mode": "chain", "chain_lags": 0, "chain_recurrent": False,
    "chain_attn": True, "chain_attn_layers": 2, "chain_attn_heads": 2,
    "chain_attn_ff": 103, "chain_attn_bias": True,
    "chain_attn_gate_init": 1.0, "chain_attn_per_dot": False,
    "prefix_recurrent": False, "prefix_attn": False,
    "num_dots": 1, "writes_per_dot": 4, "embed_dim": 36,
    "hidden_dim": 40, "focus_dim": 0,
}


def _v(loss=None, **extra):
    model = copy.deepcopy(COMMON_MODEL)
    model.update(extra)
    loss_over = {"claim": 0.25}
    if loss:
        loss_over.update(loss)
    return (model, loss_over)


# Matched-budget finalists from GPU2 (seed 0) confirmed on seeds 1 and 2.
FINALISTS = {
    "m103_base": _v(),
    "m103_claim0": _v(loss={"claim": 0.0}),
    "m_e36H36_ff116": _v(hidden_dim=36, chain_attn_ff=116),
    "m103_pa8": _v(prefix_attn=True, prefix_attn_rank=8,
                   prefix_attn_heads=2, prefix_attn_bidir=True,
                   chain_attn_ff=95),
    "m103_sum": _v(prefix_mode="sum"),
}

# Seed-0 paired claim-weight sweep at the m103_base shape/init (same init
# stream as m103_base because loss weights do not alter parameter RNG draws).
CLAIM_SWEEP = {
    "m103_claim05": _v(loss={"claim": 0.05}),
    "m103_claim10": _v(loss={"claim": 0.10}),
    "m103_claim15": _v(loss={"claim": 0.15}),
}

# Matched-budget two-dot private-weight probe (analytic count 64,223):
# num_dots=2, e28/H24/ff79, writes_per_dot=2, shared chain-attention block.
MULTIDOT = {
    "m_N2_e28H24_ff79": _v(num_dots=2, writes_per_dot=2, embed_dim=28,
                           hidden_dim=24, chain_attn_ff=79),
}

# Plan: baseline seeds 1,2; finalists seeds 1,2; seed-0 claim sweep and
# multi-dot probe; then the equal-wall-clock baseline run at the end.
ie_runs = []
for seed in (1, 2):
    for name in ("m103_claim0", "m_e36H36_ff116", "m103_pa8",
                 "m103_base", "m103_sum"):
        ie_runs.append((name, seed, FINALISTS[name]))
for name in ("m103_claim05", "m103_claim10", "m103_claim15"):
    ie_runs.append((name, 0, CLAIM_SWEEP[name]))
for name, spec in MULTIDOT.items():
    ie_runs.append((name, 0, spec))

baseline_runs = [("baseline_s1", 1), ("baseline_s2", 2)]

# Validate every planned IECNN config and exact matched-budget parameter count
# before any GPU training starts (seeds are in both model and train configs).
prevalidated = {}
for name, seed, (model_ov, loss_ov) in ie_runs:
    cfg_path = make_ie_cfg(name, model_ov, loss_ov, seed)
    cfg_dict = json.load(open(cfg_path))["model"]
    n_params = sum(
        p.numel()
        for p in IECNN(IECNNConfig(vocab_size=V, **cfg_dict)).parameters()
    )
    if n_params > 64316:
        raise SystemExit(
            f"variant {name} seed {seed} has {n_params} params > budget 64316"
        )
    # Verify the seed actually landed in the config.
    if int(cfg_dict.get("seed", -1)) != int(seed):
        raise SystemExit(f"model seed mismatch for {name} seed {seed}")
    prevalidated[f"{name}_s{seed}"] = n_params
    print(f"prevalidated {name} seed {seed}: {n_params} params (<= 64316)",
          flush=True)
for label, seed in baseline_runs:
    path = make_baseline_config(seed)
    cfg_dict = json.load(open(path))
    if int(cfg_dict["model"].get("seed", -1)) != int(seed):
        raise SystemExit(f"baseline model seed mismatch for {label}")
    print(f"prevalidated {label}: baseline d{bd}/h{bh}/L{bl}/ff{bff}", flush=True)

TIMING = {}
results = {}
variant_meta = {}

for label, seed in baseline_runs:
    cfg_path = make_baseline_config(seed)
    out = os.path.join(run_dir, f"{label}.pt")
    left = max(20.0, WORK_DEADLINE - time.time())
    cap = min(VARIANT_CAP, left * 0.8)
    t_run = time.time()
    run([
        sys.executable, "scripts/train_baseline.py",
        "--config", cfg_path, "--ubm", os.path.join(WORK, "ubm.json"),
        "--train", train_slice, "--val", pilot_val,
        "--out", out, "--device", DEVICE_ARG,
        "--steps", str(STEPS), "--batch-size", str(BATCH), "--seed", str(seed),
        "--max-seconds", f"{cap:.1f}",
    ], check=True)
    TIMING[label] = time.time() - t_run
    rec = json.load(open(out[:-3] + ".metrics.json"))
    results[label] = rec
    variant_meta[label] = {"kind": "baseline", "seed": seed, "params": bparams}
    for suffix in (".metrics.json", ".samples.json"):
        src = out[:-3] + suffix
        if os.path.exists(src):
            shutil.copy2(src, f"/kaggle/working/results/gpu_hybrid3_{label}{suffix}")

for name, seed, (model_ov, loss_ov) in ie_runs:
    cfg_path = make_ie_cfg(name, model_ov, loss_ov, seed)
    cfg_dict = json.load(open(cfg_path))["model"]
    n_params = sum(
        p.numel()
        for p in IECNN(IECNNConfig(vocab_size=V, **cfg_dict)).parameters()
    )
    if n_params > 64316:
        raise SystemExit(f"variant {name} seed {seed} has {n_params} params > budget")
    label = f"{name}_s{seed}"
    print(f"variant {label}: {n_params} params (<= 64316)", flush=True)
    out = os.path.join(run_dir, f"{label}.pt")
    left = max(20.0, WORK_DEADLINE - time.time())
    cap = min(VARIANT_CAP, left * 0.8)
    t_run = time.time()
    run([
        sys.executable, "scripts/train_iecnn.py",
        "--config", cfg_path, "--ubm", os.path.join(WORK, "ubm.json"),
        "--train", train_slice, "--val", pilot_val,
        "--out", out, "--device", DEVICE_ARG,
        "--steps", str(STEPS), "--batch-size", str(BATCH), "--seed", str(seed),
        "--max-seconds", f"{cap:.1f}",
    ], check=True)
    TIMING[label] = time.time() - t_run
    rec = json.load(open(out[:-3] + ".metrics.json"))
    results[label] = rec
    variant_meta[label] = {
        "kind": "iecnn", "name": name, "seed": seed, "params": n_params,
        "loss_config": rec.get("loss_config"),
        "model_overrides": model_ov,
    }
    for suffix in (".metrics.json", ".samples.json"):
        src = out[:-3] + suffix
        if os.path.exists(src):
            shutil.copy2(src, f"/kaggle/working/results/gpu_hybrid3_{label}{suffix}")

# Equal-wall-clock baseline: match the mean training-loop seconds of the
# 5,000-step hybrid runs on the same T4 (step 0 baseline is already 2.9718).
hybrid_elapsed = [
    rec.get("train_elapsed_sec")
    for label, rec in results.items()
    if variant_meta[label]["kind"] == "iecnn"
    and variant_meta[label]["seed"] in (1, 2)
    and rec.get("train_elapsed_sec") is not None
]
equal_seconds = round(statistics.mean(hybrid_elapsed), 1) if hybrid_elapsed else 270.0
print("equal_seconds target (mean hybrid train_elapsed_sec):", equal_seconds,
      flush=True)

eq_label = "baseline_eqclock_s0"
eq_out = os.path.join(run_dir, f"{eq_label}.pt")
eq_cfg = make_baseline_config(0)
left = max(20.0, WORK_DEADLINE - time.time())
eq_budget = min(float(equal_seconds), max(20.0, left - 30.0))
t_run = time.time()
run([
    sys.executable, "scripts/train_baseline.py",
    "--config", eq_cfg, "--ubm", os.path.join(WORK, "ubm.json"),
    "--train", train_slice, "--val", pilot_val,
    "--out", eq_out, "--device", DEVICE_ARG,
    "--steps", str(EQUAL_STEPS), "--batch-size", str(BATCH), "--seed", "0",
    "--max-seconds", f"{eq_budget:.1f}",
], check=True)
TIMING[eq_label] = time.time() - t_run
eq_rec = json.load(open(eq_out[:-3] + ".metrics.json"))
results[eq_label] = eq_rec
variant_meta[eq_label] = {
    "kind": "baseline", "seed": 0, "params": bparams,
    "equal_clock_target_sec": equal_seconds, "equal_clock_budget_sec": eq_budget,
}
for suffix in (".metrics.json", ".samples.json"):
    src = eq_out[:-3] + suffix
    if os.path.exists(src):
        shutil.copy2(src, f"/kaggle/working/results/gpu_hybrid3_{eq_label}{suffix}")

summary = {
    "dataset": "enwik8",
    "accelerator": ACCEL,
    "device": DEVICE_ARG,
    "device_str": str(DEVICE),
    "device_name": DEVICE_NAME,
    "torch": torch.__version__,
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
    "equal_clock": {
        "target_seconds": equal_seconds,
        "budget_seconds": eq_budget,
        "baseline_label": eq_label,
    },
    "variants": {
        label: {
            "best_bpb": rec["best_bpb"],
            "best_step": rec.get("best_step"),
            "params": rec["params"],
            "elapsed_sec": rec.get("elapsed_sec"),
            "train_elapsed_sec": rec.get("train_elapsed_sec"),
            "steps_completed": rec["train_config"].get("steps_completed"),
            "stop_reason": rec["train_config"].get("stop_reason"),
            "wall_sec": TIMING.get(label),
            "train_seed": rec["train_config"].get("seed"),
            "model_seed": rec.get("model_config", {}).get("seed"),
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
            "claims_per_block_per_dot": (rec.get("best_metrics") or {}).get(
                "claims_per_block_per_dot"),
            "dot_spot_claim_accuracy": (rec.get("best_metrics") or {}).get(
                "dot_spot_claim_accuracy"),
            "loss_config": rec.get("loss_config"),
            "lr": (rec.get("train_config") or {}).get("lr"),
            "model_config": rec.get("model_config"),
            "meta": variant_meta[label],
        }
        for label, rec in results.items()
    },
    "total_kernel_sec": time.time() - KERNEL_START,
}
json.dump(summary, open("/kaggle/working/results/gpu_hybrid3_summary.json", "w"), indent=2)
json.dump(manifest, open("/kaggle/working/results/gpu_hybrid3_manifest.json", "w"), indent=2)
shutil.copy2(os.path.join(WORK, "ubm.json"), "/kaggle/working/results/gpu_hybrid3_ubm.json")
print(json.dumps(summary, indent=2), flush=True)
print("GPU3_DIAG_DONE", flush=True)
