# Unconstrained attention block LM diagnostic round 4 (post-constraint-removal).
# Round 3 confirmed rope_rms beats baseline on all 3 seeds at 5k (mean 2.928 vs
# 2.988) and reaches 2.5252 at 20k (baseline 20k 2.5935); d40/h4/L2/ff180 is the
# best 5k shape (2.8936). Round 4:
#  - seeds 1/2 of rope_rms_d40h4_L2, 20k seed0, baseline seeds 1/2 at 20k
#  - LR / weight-decay probes, depth shapes L1/L3, d48h4/L2, d36h6/L2, d48h8/L2
# All attn_lm variants auto-fill dim_feedforward to fit <= baseline params.
import copy, glob, hashlib, json, os, shutil, sys, time

KERNEL_START = time.time()
TOTAL_LIMIT = int(os.environ.get("DIAG_TOTAL_SECONDS", "3300"))
WORK_DEADLINE = KERNEL_START + TOTAL_LIMIT - 90
WORK = "/tmp/iecnn_work/enwik8_gpu_diag_attn4"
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
BATCH = int(os.environ.get("DIAG_BATCH", "32"))
EVAL_BLOCKS = int(os.environ.get("DIAG_EVAL_BLOCKS", "256"))
VARIANT_CAP = float(os.environ.get("DIAG_VARIANT_SECONDS", "600"))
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
manifest["gpu_diag_attn4_run"] = {
    "purpose": "unconstrained attention LM ablation/seed/20k diagnostic",
    "pilot_train_bytes": TRAIN_BYTES,
    "pilot_val_bytes": VAL_BYTES,
    "ubm_trained_on_bytes": UBM_BYTES,
    "test_used": False,
    "pilot_train_sha256": hashlib.sha256(open(train_slice, "rb").read()).hexdigest(),
    "pilot_val_sha256": hashlib.sha256(open(pilot_val, "rb").read()).hexdigest(),
}

from iecnn.attn_model import AttnLMConfig, attn_param_count  # noqa: E402
from iecnn.torch_model import IECNN, IECNNConfig  # noqa: E402
from iecnn.ubm import UBM  # noqa: E402

ubm = UBM.load(os.path.join(WORK, "ubm.json"))
V = ubm.vocab_size
base_cfg = json.load(open(os.path.join(ROOT, "configs/v0_tiny.json")))
ie_cfg = IECNNConfig(vocab_size=V, **base_cfg["model"])
ie_params = sum(p.numel() for p in IECNN(ie_cfg).parameters())
context = base_cfg["model"]["prefix_window"] + base_cfg["model"]["block_size"] - 1

# Parameter-matched causal Transformer anchor (same selection as prior runs).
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
_, bd, bh, bl, bff, baseline_params = best
print(f"vocab {V}; IECNN budget {ie_params}; matched baseline "
      f"d={bd} h={bh} L={bl} ff={bff} params {baseline_params}", flush=True)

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

ROPE_RMS = dict(
    embed_dim=36, num_heads=2, num_layers=2,
    norm="rmsnorm", pos="rope", activation="gelu",
)
D40H4 = dict(
    embed_dim=40, num_heads=4, num_layers=2,
    norm="rmsnorm", pos="rope", activation="gelu",
)
BASELINE_MODEL = {
    "embed_dim": bd, "num_heads": bh, "num_layers": bl,
    "dim_feedforward": bff, "context_length": context,
    "dropout": 0.0, "tie_embeddings": True,
}

# Each variant: name, arch, model overrides, steps, seed, train extras
variant_defs = [
    ("rope_rms_d40h4_s1", "attn_lm", dict(D40H4), 5000, 1, {}),
    ("rope_rms_d40h4_s2", "attn_lm", dict(D40H4), 5000, 2, {}),
    ("rope_rms_d40h4_s0_20k", "attn_lm", dict(D40H4), 20000, 0,
     {"eval_every": 1000}),
    ("baseline_s1_20k", "transformer", dict(BASELINE_MODEL), 20000, 1,
     {"eval_every": 1000}),
    ("baseline_s2_20k", "transformer", dict(BASELINE_MODEL), 20000, 2,
     {"eval_every": 1000}),
    ("rope_rms_d40h4_wd0", "attn_lm", dict(D40H4), 5000, 0,
     {"weight_decay": 0.0}),
    ("rope_rms_d40h4_lr002", "attn_lm", dict(D40H4), 5000, 0,
     {"lr": 0.002}),
    ("rope_rms_d40h4_lr004", "attn_lm", dict(D40H4), 5000, 0,
     {"lr": 0.004}),
    ("rope_rms_d40h4_L3", "attn_lm",
     {**D40H4, "num_layers": 3}, 5000, 0, {}),
    ("rope_rms_d40h4_L1", "attn_lm",
     {**D40H4, "num_layers": 1}, 5000, 0, {}),
    ("rope_rms_d48h4_L2", "attn_lm",
     {**D40H4, "embed_dim": 48}, 5000, 0, {}),
    ("rope_rms_d36h6_L2", "attn_lm",
     {**ROPE_RMS, "num_heads": 6}, 5000, 0, {}),
    ("rope_rms_d48h8_L2", "attn_lm",
     {**D40H4, "embed_dim": 48, "num_heads": 8}, 5000, 0, {}),
]

want = [s.strip() for s in os.environ.get("DIAG_VARIANTS", "").split(",") if s.strip()]
if want:
    variant_defs = [v for v in variant_defs if v[0] in want]
    if not variant_defs:
        raise SystemExit(f"DIAG_VARIANTS={want} selected no known variants")


def resolve_model(name, arch, overrides, seed):
    m = copy.deepcopy(overrides)
    m.setdefault("context_length", context)
    if arch == "transformer":
        m["seed"] = seed
        return m
    m.setdefault("prefix_len", int(base_cfg["model"]["prefix_window"]))
    m.setdefault("prefix_bidir", False)
    m.setdefault("dropout", 0.0)
    m.setdefault("tie_embeddings", True)
    m["seed"] = seed
    if "dim_feedforward" not in m:
        best_ff, best_count = None, -1
        for ff in range(8, 513):
            cand = {k: v for k, v in m.items() if k != "arch"}
            cand["vocab_size"] = V
            cand["dim_feedforward"] = ff
            count = attn_param_count(AttnLMConfig(**cand))
            if count <= baseline_params and count > best_count:
                best_ff, best_count = ff, count
        if best_ff is None:
            raise SystemExit(f"no ff fits budget for {name}")
        m["dim_feedforward"] = best_ff
    return m


TIMING = {}
results = {}
for name, arch, overrides, steps, seed, tr_extra in variant_defs:
    model_cfg = resolve_model(name, arch, overrides, seed)
    tr_cfg = dict(
        batch_size=BATCH, steps=steps, lr=0.003, warmup=100,
        log_every=max(200, steps // 25), eval_every=500 if steps <= 5000 else 1000,
        eval_blocks=EVAL_BLOCKS, seed=seed, max_seconds=None,
    )
    tr_cfg.update(tr_extra)
    cfg = {
        "model": {"arch": arch, **model_cfg},
        "train": tr_cfg,
        "generation": {
            "prompts": PROMPTS, "max_new_tokens": 64,
            "temperatures": [0.0, 0.7], "seed": seed,
        },
    }
    cfg_path = os.path.join(cfg_dir, f"attn4_{name}.json")
    json.dump(cfg, open(cfg_path, "w"), indent=2)
    out = os.path.join(run_dir, f"{name}.pt")
    left = max(20.0, WORK_DEADLINE - time.time())
    cap = min(VARIANT_CAP, left * 0.8)
    if steps > 5000:
        cap = min(VARIANT_CAP * 2.0, left * 0.8)
    t_run = time.time()
    run([
        sys.executable, "scripts/train_baseline.py",
        "--config", cfg_path, "--ubm", os.path.join(WORK, "ubm.json"),
        "--train", train_slice, "--val", pilot_val,
        "--out", out, "--device", DEVICE_ARG,
        "--steps", str(steps), "--batch-size", str(BATCH),
        "--seed", str(seed), "--max-seconds", f"{cap:.1f}",
    ], check=True)
    TIMING[name] = time.time() - t_run
    rec = json.load(open(out[:-3] + ".metrics.json"))
    rec["_variant_meta"] = {
        "name": name, "arch": arch, "steps": steps, "seed": seed,
        "train_extra": tr_extra, "wall_sec": TIMING[name],
    }
    results[name] = rec
    for suffix in (".metrics.json", ".samples.json"):
        src = out[:-3] + suffix
        if os.path.exists(src):
            shutil.copy2(src, f"/kaggle/working/results/attn4_{name}{suffix}")

summary = {
    "dataset": "enwik8",
    "accelerator": ACCEL,
    "device": DEVICE_ARG,
    "device_str": str(DEVICE),
    "device_name": DEVICE_NAME,
    "torch": torch.__version__,
    "batch_size": BATCH,
    "eval_blocks": EVAL_BLOCKS,
    "variant_cap_seconds": VARIANT_CAP,
    "pilot_train_bytes": TRAIN_BYTES,
    "pilot_val_bytes": VAL_BYTES,
    "ubm_trained_on_bytes": UBM_BYTES,
    "ubm_vocab": V,
    "ubm_fingerprint": ubm.training_fingerprint,
    "baseline_params": baseline_params,
    "baseline_config": {
        "embed_dim": bd, "num_heads": bh, "num_layers": bl,
        "dim_feedforward": bff, "context_length": context,
    },
    "variants": {
        name: {
            "arch": rec.get("model_config", {}).get("arch", "transformer"),
            "best_bpb": rec["best_bpb"],
            "best_step": rec.get("best_step"),
            "params": rec["params"],
            "elapsed_sec": rec.get("elapsed_sec"),
            "train_elapsed_sec": rec.get("train_elapsed_sec"),
            "steps_completed": rec["train_config"].get("steps_completed"),
            "stop_reason": rec["train_config"].get("stop_reason"),
            "wall_sec": TIMING.get(name),
            "meta": rec.get("_variant_meta"),
            "accuracy": (rec.get("best_metrics") or {}).get("accuracy"),
            "bits_per_token": (rec.get("best_metrics") or {}).get("bits_per_token"),
            "per_spot_bpb": (rec.get("best_metrics") or {}).get("per_spot_bpb"),
            "per_spot_accuracy": (rec.get("best_metrics") or {}).get(
                "per_spot_accuracy"
            ),
            "model_config": rec.get("model_config"),
            "train_config": {
                k: rec.get("train_config", {}).get(k)
                for k in ("prefix_window", "block_size", "steps", "batch_size",
                          "lr", "warmup", "seed", "eval_blocks", "schedule",
                          "min_lr_ratio", "weight_decay", "steps_completed",
                          "stop_reason")
            },
        }
        for name, rec in results.items()
    },
    "total_kernel_sec": time.time() - KERNEL_START,
}
json.dump(summary, open("/kaggle/working/results/attn4_diag_summary.json", "w"), indent=2)
json.dump(manifest, open("/kaggle/working/results/attn4_diag_manifest.json", "w"), indent=2)
shutil.copy2(os.path.join(WORK, "ubm.json"), "/kaggle/working/results/attn4_diag_ubm.json")
print(json.dumps({k: v for k, v in summary.items() if k != "variants"}, indent=2), flush=True)
for name, v in summary["variants"].items():
    print(f"{name:24s} bpb {v['best_bpb']:.4f} params {v['params']} "
          f"step {v['best_step']} wall {v['wall_sec']:.1f}s "
          f"ff {(v['model_config'] or {}).get('dim_feedforward')}", flush=True)
print("ATTN4_DIAG_DONE", flush=True)
