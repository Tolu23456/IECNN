# Unconstrained dot-based IECNN hybrid GPU6: target-free dot-workspace context
# paired ablation (matched budget), compiled 2-round speed/parity, reduce-overhead
# compile mode, compiled baseline speed/parity and equal-clock curve; experiment
# branch only.
# Keeps dots, workspace writes/coverage, settlement, prefix and chain/prefix-spot
# equations while adding the causal attention residual over prefix + observed
# targets (never receives targets in forward).
import copy, glob, hashlib, json, os, shutil, statistics

KERNEL_START = time.time()
TOTAL_LIMIT = int(os.environ.get("DIAG_TOTAL_SECONDS", "3300"))
WORK_DEADLINE = KERNEL_START + TOTAL_LIMIT - 90
WORK = "/tmp/iecnn_work/enwik8_gpu_hybrid6"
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
VARIANT_CAP = float(os.environ.get("DIAG_VARIANT_SECONDS", "420"))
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
    "purpose": "unconstrained dot-based IECNN hybrid GPU6 dot-context/compile/2round diagnostic",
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


# GPU6 plan: matched-budget paired dot-workspace context ablation (ff=102 so
# dot_ctx +181 params fits <=64,316), compiled throughput/parity including
# 2-round r2sr1 and reduce-overhead mode, plus compiled baseline speed/parity.
# All IECNN variants compile (GPU5 confirmed exact eager/compile bpb parity);
# dot_ctx zero-init gate/basis ensures identical init to the paired off control.
CLAIM15_BASE = _v(loss={"claim": 0.15})
FF102 = {"chain_attn_ff": 102}
CTX_ON = {"chain_attn_dot_ctx": True, "chain_attn_dot_ctx_gate_init": 0.0}
CTX_ON_G025 = {"chain_attn_dot_ctx": True, "chain_attn_dot_ctx_gate_init": 0.25}
C2 = {"compile": True}
C2_RO = {"compile": True, "compile_mode": "reduce-overhead"}

dc_off_ff102 = _v(loss={"claim": 0.15}, **FF102)
dc_on_ff102 = _v(loss={"claim": 0.15}, **FF102, **CTX_ON)
dc_on_g025 = _v(loss={"claim": 0.15}, **FF102, **CTX_ON_G025)
dc_off_r2 = _v(loss={"claim": 0.15}, max_rounds=2, stable_rounds=1, **FF102)
dc_on_r2 = _v(
    loss={"claim": 0.15}, max_rounds=2, stable_rounds=1, **FF102, **CTX_ON
)
r2_ff103 = _v(loss={"claim": 0.15}, max_rounds=2, stable_rounds=1)

ie_runs = []
for seed in (0, 1, 2):
    ie_runs.append(("dc_off_ff102", seed, dc_off_ff102, C2))
for seed in (0, 1, 2):
    ie_runs.append(("dc_on_ff102", seed, dc_on_ff102, C2))
ie_runs.extend([
    ("dc_on_g025", 0, dc_on_g025, C2),
    ("dc_off_r2", 0, dc_off_r2, C2),
    ("dc_on_r2", 0, dc_on_r2, C2),
    ("r2_ff103_compile", 0, r2_ff103, C2),
    ("dc_on_ff102_ro", 0, dc_on_ff102, C2_RO),
])

# No 5k baseline reruns in GPU6; baseline seeds 0/1/2 are recorded in
# GPU2/GPU3 and only the re-timed equal-clock baseline runs below.
baseline_runs = [("baseline_compile_s0", 0)]

# Validate every planned IECNN config and exact matched-budget parameter count
# before any GPU training starts (seeds are in both model and train configs).
prevalidated = {}
for name, seed, (model_ov, loss_ov), train_ov in ie_runs:
    cfg_path = make_ie_cfg(name, model_ov, loss_ov, seed, train_ov)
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
    if train_ov and bool(train_ov.get("compile", False)):
        if not bool(json.load(open(cfg_path))["train"].get("compile", False)):
            raise SystemExit(f"compile flag missing for {name} seed {seed}")
    prevalidated[f"{name}_s{seed}"] = n_params
    print(f"prevalidated {name} seed {seed}: {n_params} params (<= 64316)",
          flush=True)
for label, seed in baseline_runs:
    path = make_baseline_config(seed)
    cfg_dict = json.load(open(path))
    if int(cfg_dict["model"].get("seed", -1)) != int(seed):
        raise SystemExit(f"baseline model seed mismatch for {label}")
    print(f"prevalidated {label}: baseline d{bd}/h{bh}/L{bl}/ff{bff}", flush=True)
# Prevalidate the equal-clock baseline config seed too.
eq_cfg_check = make_baseline_config(0)
if int(json.load(open(eq_cfg_check))["model"].get("seed", -1)) != 0:
    raise SystemExit("baseline equal-clock model seed mismatch")
print(f"prevalidated equal-clock baseline: d{bd}/h{bh}/L{bl}/ff{bff}", flush=True)


def _component_profile():
    """Time major step components on the same T4 for iteration-010 targets."""
    from iecnn.losses import LossWeights as _LW, iecnn_loss as _loss
    from iecnn.attn_blocks import chain_attn_teacher_logits as _teacher
    from iecnn.train import make_batch_tensor as _mbt
    from iecnn.devices import (
        make_generator as _mkgen,
        random_starts as _rstarts,
        synchronize as _synchronize,
    )
    model_ov, loss_ov = CLAIM15_BASE
    cfg_d = copy.deepcopy(base_cfg)
    cfg_d["model"].update(model_ov)
    cfg_d["model"]["seed"] = 0
    pcfg = IECNNConfig(vocab_size=V, **cfg_d["model"])
    pmodel = IECNN(pcfg).to(DEVICE)
    ploss_cfg = _LW(**loss_ov)
    popt = torch.optim.AdamW(pmodel.parameters(), lr=train_common["lr"])
    pgen = torch.Generator().manual_seed(1234)
    B, W, K = BATCH, pcfg.prefix_window, pcfg.block_size
    pprefix = torch.randint(0, V, (B, W), generator=pgen).to(DEVICE)
    pmask = torch.ones((B, W), dtype=torch.float32, device=DEVICE)
    ptgt = torch.randint(0, V, (B, K), generator=pgen).to(DEVICE)

    def _sync():
        _synchronize(DEVICE)

    for _ in range(3):
        out = pmodel(pprefix, pmask)
        loss, _ = _loss(out, ptgt, ploss_cfg)
        popt.zero_grad(set_to_none=True)
        loss.backward()
        popt.step()
    _sync()
    tok = torch.randint(0, V, (20000,), generator=pgen).to(DEVICE)
    dgen = _mkgen(DEVICE, 7)
    _sync()
    t = time.perf_counter()
    for _ in range(50):
        st = _rstarts(tok.numel() - K + 1, B, DEVICE, dgen)
        pfx, msk, tg = _mbt(tok, st, W, K)
    _sync()
    data_ms = (time.perf_counter() - t) * 1000.0 / 50
    _sync()
    t = time.perf_counter()
    for _ in range(20):
        out = pmodel(pprefix, pmask)
    _sync()
    fwd_ms = (time.perf_counter() - t) * 1000.0 / 20
    _sync()
    t = time.perf_counter()
    for _ in range(20):
        out = pmodel(pprefix, pmask)
        loss, _ = _loss(out, ptgt, ploss_cfg)
    _sync()
    fwdloss_ms = (time.perf_counter() - t) * 1000.0 / 20
    _sync()
    t = time.perf_counter()
    for _ in range(20):
        out = pmodel(pprefix, pmask)
        loss, _ = _loss(out, ptgt, ploss_cfg)
        popt.zero_grad(set_to_none=True)
        loss.backward()
    _sync()
    fwdbwd_ms = (time.perf_counter() - t) * 1000.0 / 20
    _sync()
    t = time.perf_counter()
    for _ in range(20):
        out = pmodel(pprefix, pmask)
        loss, _ = _loss(out, ptgt, ploss_cfg)
        popt.zero_grad(set_to_none=True)
        loss.backward()
        popt.step()
    _sync()
    full_ms = (time.perf_counter() - t) * 1000.0 / 20
    with torch.no_grad():
        out = pmodel(pprefix, pmask)
        joint = out["joint"]
    _sync()
    t = time.perf_counter()
    with torch.no_grad():
        for _ in range(30):
            _ = _teacher(joint, ptgt)
    _sync()
    teacher_ms = (time.perf_counter() - t) * 1000.0 / 30
    prof = {
        "data_ms": round(data_ms, 3),
        "forward_ms": round(fwd_ms, 3),
        "forward_loss_ms": round(fwdloss_ms, 3),
        "forward_loss_backward_ms": round(fwdbwd_ms, 3),
        "full_step_ms": round(full_ms, 3),
        "teacher_logits_ms": round(teacher_ms, 3),
    }
    print("component_profile_ms", json.dumps(prof), flush=True)
    return prof


component_profile = _component_profile()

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
        "--max-seconds", f"{cap:.1f}", "--compile",
    ], check=True)
    TIMING[label] = time.time() - t_run
    rec = json.load(open(out[:-3] + ".metrics.json"))
    results[label] = rec
    variant_meta[label] = {"kind": "baseline", "seed": seed, "params": bparams}
    for suffix in (".metrics.json", ".samples.json"):
        src = out[:-3] + suffix
        if os.path.exists(src):
            shutil.copy2(src, f"/kaggle/working/results/gpu_hybrid6_{label}{suffix}")

for name, seed, (model_ov, loss_ov), train_ov in ie_runs:
    cfg_path = make_ie_cfg(name, model_ov, loss_ov, seed, train_ov)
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
        "train_overrides": train_ov,
    }
    for suffix in (".metrics.json", ".samples.json"):
        src = out[:-3] + suffix
        if os.path.exists(src):
            shutil.copy2(src, f"/kaggle/working/results/gpu_hybrid6_{label}{suffix}")

# Equal-clock baseline: run to the longest full-round hybrid train-loop time
# in this kernel; eval_history records intermediate steps/elapsed times so any
# smaller hybrid wall-clock budget can be compared directly.
hybrid_elapsed = [
    TIMING.get(label) or rec.get("train_elapsed_sec")
    for label, rec in results.items()
    if variant_meta[label]["kind"] == "iecnn"
    and rec.get("train_elapsed_sec") is not None
]
full_round_elapsed = [
    TIMING.get(label) or rec.get("train_elapsed_sec")
    for label, rec in results.items()
    if variant_meta[label]["kind"] == "iecnn"
    and rec.get("train_elapsed_sec") is not None
    and int((rec.get("model_config") or {}).get("max_rounds", 4)) == 4
]
equal_seconds = (
    round(max(full_round_elapsed), 1) if full_round_elapsed
    else (round(statistics.mean(hybrid_elapsed), 1) if hybrid_elapsed else 180.0)
)
print("equal_seconds target (max full-round hybrid wall_sec incl compile warmup):",
      equal_seconds, "mean all:", round(statistics.mean(hybrid_elapsed), 1)
      if hybrid_elapsed else None, flush=True)

eq_label = "baseline_eqclock_s0"
eq_out = os.path.join(run_dir, f"{eq_label}.pt")
eq_cfg = make_baseline_config(0)
left = max(20.0, WORK_DEADLINE - time.time())
eq_budget = min(float(equal_seconds), max(20.0, left - 30.0))
eq_skipped = bool(left < 60.0)
if not eq_skipped:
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
        "equal_clock_target_sec": equal_seconds,
        "equal_clock_budget_sec": eq_budget,
    }
    for suffix in (".metrics.json", ".samples.json"):
        src = eq_out[:-3] + suffix
        if os.path.exists(src):
            shutil.copy2(src, f"/kaggle/working/results/gpu_hybrid6_{eq_label}{suffix}")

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
        "skipped": eq_skipped,
        "baseline_label": eq_label,
        "hybrid_elapsed_values": hybrid_elapsed,
        "full_round_max_seconds": (
            max(full_round_elapsed) if full_round_elapsed else None
        ),
    },
    "component_profile_ms": component_profile,
    "parity_reference_bpb": {
        "m103_claim15_s0_gpu4_eager": 2.9324,
        "m103_claim15_r2sr1_s0_gpu5_eager": 2.9329,
        "baseline_s0_gpu3_eager": 2.9718,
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
            "steps_per_sec": rec.get("steps_per_sec"),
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
            "compile": (rec.get("train_config") or {}).get("compile"),
            "compile_requested": (rec.get("train_config") or {}).get(
                "compile_requested"),
            "compile_warmup_sec": rec.get("compile_warmup_sec"),
            "model_config": rec.get("model_config"),
            "meta": variant_meta[label],
        }
        for label, rec in results.items()
    },
    "total_kernel_sec": time.time() - KERNEL_START,
}
json.dump(summary, open("/kaggle/working/results/gpu_hybrid6_summary.json", "w"), indent=2)
json.dump(manifest, open("/kaggle/working/results/gpu_hybrid6_manifest.json", "w"), indent=2)
shutil.copy2(os.path.join(WORK, "ubm.json"), "/kaggle/working/results/gpu_hybrid6_ubm.json")
print(json.dumps(summary, indent=2), flush=True)
print("GPU6_DIAG_DONE", flush=True)
