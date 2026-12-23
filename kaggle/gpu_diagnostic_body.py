# Accelerator diagnostic (CUDA GPU or PyTorch/XLA TPU) after the design fixes:
# order-aware prefix, m=1 writes with voluntary extras, tuned settlement
# thresholds, rebalanced dot capacity and vectorized GPU batching/write
# selection. Compares full vs order-blind prefix, R=1, plain-average,
# single-dot and matched causal baseline on enwik8 slices.
import copy, glob, hashlib, json, os, shutil

KERNEL_START = time.time()
TOTAL_LIMIT = int(os.environ.get("DIAG_TOTAL_SECONDS", "1800"))
WORK_DEADLINE = KERNEL_START + TOTAL_LIMIT - 90
WORK = "/tmp/iecnn_work/enwik8_gpu_diag"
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
manifest["gpu_diag_run"] = {
    "purpose": "short GPU diagnostic after architecture/optimization fixes",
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
    ("full", {}, None),
    ("order_blind_prefix", {"prefix_mode": "sum"}, None),
    ("r1", {"max_rounds": 1}, None),
    ("plain_average", {"merge_mode": "plain_average"}, None),
    ("single_dot", {"num_dots": 1, "writes_per_dot": 4}, None),
    ("proposal", {}, {"proposal": 0.5}),
    ("recent4", {"prefix_recent": 4}, None),
    ("recent6", {"prefix_recent": 6}, None),
    ("recent12", {"prefix_recent": 12}, None),
    ("sharp", {"read_temperature": 0.5}, None),
    ("out_bias", {"output_bias": True}, None),
    ("dense_writes", {"writes_per_dot": 4, "extra_write_threshold": 0.0}, None),
    ("dense_prop", {"writes_per_dot": 4, "extra_write_threshold": 0.0}, {"proposal": 0.5}),
    ("two_dot", {"num_dots": 2, "writes_per_dot": 2, "embed_dim": 18, "hidden_dim": 52}, None),
    ("single_big", {"num_dots": 1, "writes_per_dot": 4, "embed_dim": 28, "hidden_dim": 80}, None),
    # Local-lag prefix feature experiments (order-sensitive token n-gram
    # detectors inside each dot before the nonlinearity; no attention).
    ("conv3", {"prefix_lags": 3}, None),
    ("conv5", {"prefix_lags": 5}, None),
    ("conv5_recent4", {"prefix_lags": 5, "prefix_recent": 4}, None),
    ("conv5_dense", {"prefix_lags": 5, "writes_per_dot": 4}, None),
    ("conv5_prop", {"prefix_lags": 5}, {"proposal": 0.5}),
    ("conv5_singlebig", {"num_dots": 1, "writes_per_dot": 4, "embed_dim": 28, "hidden_dim": 80, "prefix_lags": 5}, None),
    ("conv5_two_dot", {"num_dots": 2, "writes_per_dot": 2, "embed_dim": 18, "hidden_dim": 52, "prefix_lags": 5}, None),
    # Joint pairwise chain-MRF block readout (targets still only in loss/eval).
    ("mrf", {"joint_mode": "mrf"}, None),
    ("mrf_conv5", {"joint_mode": "mrf", "prefix_lags": 5}, None),
    ("mrf_prop", {"joint_mode": "mrf"}, {"proposal": 0.5}),
    ("mrf_singlebig", {"joint_mode": "mrf", "num_dots": 1, "writes_per_dot": 4, "embed_dim": 28, "hidden_dim": 80, "prefix_lags": 5}, None),
    ("mrf_two_dot", {"joint_mode": "mrf", "num_dots": 2, "writes_per_dot": 2, "embed_dim": 18, "hidden_dim": 52, "prefix_lags": 5}, None),
    # Causal directed-chain joint readout (same bilinear pair maps, O(KV)
    # sequential normalization; forward still sees prefix only).
    ("chain", {"joint_mode": "chain"}, None),
    ("chain2", {"joint_mode": "chain", "chain_lags": 2}, None),
    ("chain3", {"joint_mode": "chain", "chain_lags": 3}, None),
    ("chain_conv5", {"joint_mode": "chain", "prefix_lags": 5}, None),
    ("chain2_conv5", {"joint_mode": "chain", "chain_lags": 2, "prefix_lags": 5}, None),
    ("chain_prop", {"joint_mode": "chain"}, {"proposal": 0.5}),
    ("chain_recent6", {"joint_mode": "chain", "prefix_recent": 6}, None),
    ("chain_singlebig", {"joint_mode": "chain", "num_dots": 1, "writes_per_dot": 4, "embed_dim": 28, "hidden_dim": 80, "prefix_lags": 5}, None),
    ("chain_singlebig_nolag", {"joint_mode": "chain", "num_dots": 1, "writes_per_dot": 4, "embed_dim": 28, "hidden_dim": 80}, None),
    ("chain2_singlebig", {"joint_mode": "chain", "chain_lags": 2, "num_dots": 1, "writes_per_dot": 4, "embed_dim": 28, "hidden_dim": 80, "prefix_lags": 5}, None),
    ("chain3_singlebig", {"joint_mode": "chain", "chain_lags": 3, "num_dots": 1, "writes_per_dot": 4, "embed_dim": 28, "hidden_dim": 80, "prefix_lags": 5}, None),
    ("chain3_singlebig_nolag", {"joint_mode": "chain", "chain_lags": 3, "num_dots": 1, "writes_per_dot": 4, "embed_dim": 28, "hidden_dim": 80}, None),
    ("conv5_singlebig_nolag", {"num_dots": 1, "writes_per_dot": 4, "embed_dim": 28, "hidden_dim": 80}, None),
    ("chain_pd", {"joint_mode": "chain", "pair_per_dot": True}, None),
    ("chain3_pd", {"joint_mode": "chain", "chain_lags": 3, "pair_per_dot": True}, None),
    ("chain_pd_conv5", {"joint_mode": "chain", "pair_per_dot": True, "prefix_lags": 5}, None),
    ("conv2", {"prefix_lags": 5, "prefix_conv_layers": 2, "prefix_conv_kernel": 3}, None),
    ("conv2_singlebig", {"num_dots": 1, "writes_per_dot": 4, "embed_dim": 28, "hidden_dim": 80, "prefix_lags": 5, "prefix_conv_layers": 2, "prefix_conv_kernel": 3}, None),
    ("chain_pd_conv2", {"joint_mode": "chain", "pair_per_dot": True, "prefix_lags": 5, "prefix_conv_layers": 2, "prefix_conv_kernel": 3}, None),
    ("chain3_pd_conv2", {"joint_mode": "chain", "chain_lags": 3, "pair_per_dot": True, "prefix_lags": 5, "prefix_conv_layers": 2, "prefix_conv_kernel": 3}, None),
    ("chain3_singlebig_conv2", {"joint_mode": "chain", "chain_lags": 3, "num_dots": 1, "writes_per_dot": 4, "embed_dim": 28, "hidden_dim": 80, "prefix_lags": 5, "prefix_conv_layers": 2, "prefix_conv_kernel": 3}, None),
    ("mrf_pd", {"joint_mode": "mrf", "pair_per_dot": True}, None),
    ("chain_two_dot", {"joint_mode": "chain", "num_dots": 2, "writes_per_dot": 2, "embed_dim": 18, "hidden_dim": 52, "prefix_lags": 5}, None),
    # Causal recurrent chain state over previous target tokens (prefix-only
    # forward; sequential conditional normalization in loss/decode).
    ("chain_rec", {"joint_mode": "chain", "chain_recurrent": True}, None),
    ("chain3_rec", {"joint_mode": "chain", "chain_lags": 3, "chain_recurrent": True}, None),
    ("chain_rec_pd", {"joint_mode": "chain", "chain_recurrent": True, "pair_per_dot": True}, None),
    ("chain_rec_singlebig", {"joint_mode": "chain", "chain_recurrent": True, "num_dots": 1, "writes_per_dot": 4, "embed_dim": 28, "hidden_dim": 80, "prefix_lags": 5}, None),
    ("chain3_rec_singlebig", {"joint_mode": "chain", "chain_lags": 3, "chain_recurrent": True, "num_dots": 1, "writes_per_dot": 4, "embed_dim": 28, "hidden_dim": 80, "prefix_lags": 5}, None),
    ("chain3_rec_big", {"joint_mode": "chain", "chain_lags": 3, "chain_recurrent": True, "num_dots": 1, "writes_per_dot": 4, "embed_dim": 32, "hidden_dim": 64, "prefix_lags": 5}, None),
    ("chain_rec_singlebig_nolag", {"joint_mode": "chain", "chain_recurrent": True, "num_dots": 1, "writes_per_dot": 4, "embed_dim": 28, "hidden_dim": 80}, None),
    ("chain3_rec_singlebig_nolag", {"joint_mode": "chain", "chain_lags": 3, "chain_recurrent": True, "num_dots": 1, "writes_per_dot": 4, "embed_dim": 28, "hidden_dim": 80}, None),
    ("chain3_rec_big_nolag", {"joint_mode": "chain", "chain_lags": 3, "chain_recurrent": True, "num_dots": 1, "writes_per_dot": 4, "embed_dim": 32, "hidden_dim": 64}, None),
    ("chain3_singlebig_conv2_nolag", {"joint_mode": "chain", "chain_lags": 3, "num_dots": 1, "writes_per_dot": 4, "embed_dim": 28, "hidden_dim": 80, "prefix_conv_layers": 2, "prefix_conv_kernel": 3}, None),
]
# Focused follow-up variants: single-dot chain3 base with optional wider
# bounded recurrences, non-settling thresholds, output bias/sharp reads,
# width changes, and training/loss hyperparameter probes.
_SB = {
    "joint_mode": "chain", "chain_lags": 3, "num_dots": 1,
    "writes_per_dot": 4, "embed_dim": 28, "hidden_dim": 80,
}
variants += [
    ("chain3_sb_ref", dict(_SB), None),
    ("chain3_sb_prefrec", {**_SB, "prefix_recurrent": True}, None),
    ("chain3_sb_prefrec48", {**_SB, "prefix_recurrent": True, "prefix_scan_hidden": 48}, None),
    ("chain3_sb_prefrec64", {**_SB, "prefix_recurrent": True, "prefix_scan_hidden": 64}, None),
    ("chain3_sb_bothrec", {**_SB, "prefix_recurrent": True, "chain_recurrent": True}, None),
    ("chain3_sb_bothrec48", {**_SB, "prefix_recurrent": True, "prefix_scan_hidden": 48, "chain_recurrent": True, "chain_hidden": 48}, None),
    ("chain3_sb_nosettle", {**_SB, "support_threshold": 0.99, "conflict_threshold": 1.0, "change_threshold": 1.0, "stable_rounds": 4}, None),
    ("chain3_sb_outbias", {**_SB, "output_bias": True}, None),
    ("chain3_sb_sharp_bias", {**_SB, "read_temperature": 0.5, "output_bias": True}, None),
    ("chain3_sb_e32", {"joint_mode": "chain", "chain_lags": 3, "num_dots": 1, "writes_per_dot": 4, "embed_dim": 32, "hidden_dim": 72}, None),
    ("chain3_sb_e40", {"joint_mode": "chain", "chain_lags": 3, "num_dots": 1, "writes_per_dot": 4, "embed_dim": 40, "hidden_dim": 48}, None),
    ("chain3_sb_lags5", {**_SB, "prefix_lags": 5}, None),
    ("chain3_sb_conv2", {**_SB, "prefix_conv_layers": 2, "prefix_conv_kernel": 3}, None),
    ("chain3_sb_rec48_nopair", {**_SB, "chain_lags": 0, "chain_recurrent": True, "chain_hidden": 48, "prefix_recurrent": True, "prefix_scan_hidden": 48}, None),
    ("t_lr0001", dict(_SB), None, {"lr": 0.001}),
    ("t_lr0002", dict(_SB), None, {"lr": 0.002}),
    ("t_lr0006", dict(_SB), None, {"lr": 0.006}),
    ("t_claim0", dict(_SB), {"claim": 0.0}, None),
    ("t_claim025", dict(_SB), {"claim": 0.25}, None),
    ("t_claim05", dict(_SB), {"claim": 0.5}, None),
    ("t_claim2", dict(_SB), {"claim": 2.0}, None),
    ("t_nobid", dict(_SB), {"bid": 0.0}, None),
    ("t_conf0", dict(_SB), {"conf": 0.0}, None),
    ("t_prop", dict(_SB), {"proposal": 0.5}, None),
    ("t_nobid_claim05", dict(_SB), {"bid": 0.0, "claim": 0.5}, None),
    # Architecture probes: wider tied output rank vs hidden width, wider
    # recurrent chain state, and a direct prefix->claim readout shortcut.
    ("a_ref", dict(_SB), None),
    ("a_e32h64", {"joint_mode": "chain", "chain_lags": 3, "num_dots": 1,
                  "writes_per_dot": 4, "embed_dim": 32, "hidden_dim": 64}, None),
    ("a_e40h40", {"joint_mode": "chain", "chain_lags": 3, "num_dots": 1,
                  "writes_per_dot": 4, "embed_dim": 40, "hidden_dim": 40}, None),
    ("a_e32h56_rec32", {"joint_mode": "chain", "chain_lags": 3, "num_dots": 1,
                        "writes_per_dot": 4, "embed_dim": 32, "hidden_dim": 56,
                        "chain_recurrent": True, "chain_hidden": 32}, None),
    ("a_e28h64_rec48", {"joint_mode": "chain", "chain_lags": 3, "num_dots": 1,
                        "writes_per_dot": 4, "embed_dim": 28, "hidden_dim": 64,
                        "chain_recurrent": True, "chain_hidden": 48}, None),
    ("a_e32h64_lag1_rec32", {"joint_mode": "chain", "chain_lags": 1, "num_dots": 1,
                             "writes_per_dot": 4, "embed_dim": 32, "hidden_dim": 64,
                             "chain_recurrent": True, "chain_hidden": 32}, None),
    ("a_e36h48_lag1_rec36", {"joint_mode": "chain", "chain_lags": 1, "num_dots": 1,
                             "writes_per_dot": 4, "embed_dim": 36, "hidden_dim": 48,
                             "chain_recurrent": True, "chain_hidden": 36}, None),
    ("a_skip", {**_SB, "readout_skip": True}, None),
    # Arch4: reallocate the focus-state parameter budget (focus_dim=0/16)
    # into recurrences, width, prefix interaction features, and readout skips.
    # All variants use the reduced claim-auxiliary weight (0.25) selected by
    # the train diagnostic, with block loss dominant.
    ("x_f0_bothrec48_lag3", {
        **_SB, "focus_dim": 0, "prefix_recurrent": True,
        "prefix_scan_hidden": 48, "chain_recurrent": True, "chain_hidden": 48,
    }, {"claim": 0.25}),
    ("x_f0_bothrec48_lag0", {
        **_SB, "focus_dim": 0, "chain_lags": 0, "prefix_recurrent": True,
        "prefix_scan_hidden": 48, "chain_recurrent": True, "chain_hidden": 48,
    }, {"claim": 0.25}),
    ("x_f0_bothrec48_lag0_every", {
        **_SB, "focus_dim": 0, "chain_lags": 0, "prefix_recurrent": True,
        "prefix_scan_hidden": 48, "chain_recurrent": True, "chain_hidden": 48,
        "chain_ctx_every_step": True,
    }, {"claim": 0.25}),
    ("x_f0_bothrec48_lag0_ctx", {
        **_SB, "focus_dim": 0, "chain_lags": 0, "prefix_recurrent": True,
        "prefix_scan_hidden": 48, "chain_recurrent": True, "chain_hidden": 48,
        "chain_context": True,
    }, {"claim": 0.25}),
    ("x_f0_bothrec48_lag0_skip", {
        **_SB, "focus_dim": 0, "chain_lags": 0, "prefix_recurrent": True,
        "prefix_scan_hidden": 48, "chain_recurrent": True, "chain_hidden": 48,
        "readout_skip": True,
    }, {"claim": 0.25}),
    ("x_f0_bothrec48_lag0_pair16", {
        **_SB, "focus_dim": 0, "chain_lags": 0, "prefix_recurrent": True,
        "prefix_scan_hidden": 48, "chain_recurrent": True, "chain_hidden": 48,
        "prefix_pair_rank": 8, "prefix_pair_out": 16,
    }, {"claim": 0.25}),
    ("x_f16_bothrec48_lag0", {
        **_SB, "focus_dim": 16, "chain_lags": 0, "prefix_recurrent": True,
        "prefix_scan_hidden": 48, "chain_recurrent": True, "chain_hidden": 48,
    }, {"claim": 0.25}),
    ("x_f0_bothrec48_lag0_H88", {
        **_SB, "focus_dim": 0, "chain_lags": 0, "prefix_recurrent": True,
        "prefix_scan_hidden": 48, "chain_recurrent": True, "chain_hidden": 48,
        "hidden_dim": 88,
    }, {"claim": 0.25}),
    # Arch5: follow up the arch3 best shape (e36, H48, chain_lags=1,
    # chain_recurrent=36) after reallocating focus-state parameters.
    # All use single-dot chain readout, 4 writes, claim loss weight 0.25.
    ("y_f0_base", {
        "joint_mode": "chain", "chain_lags": 1, "num_dots": 1,
        "writes_per_dot": 4, "embed_dim": 36, "hidden_dim": 48,
        "focus_dim": 0, "chain_recurrent": True, "chain_hidden": 36,
    }, {"claim": 0.25}),
    ("y_f0_rec48", {
        "joint_mode": "chain", "chain_lags": 1, "num_dots": 1,
        "writes_per_dot": 4, "embed_dim": 36, "hidden_dim": 48,
        "focus_dim": 0, "chain_recurrent": True, "chain_hidden": 48,
    }, {"claim": 0.25}),
    ("y_f0_rec48_pref36", {
        "joint_mode": "chain", "chain_lags": 1, "num_dots": 1,
        "writes_per_dot": 4, "embed_dim": 36, "hidden_dim": 48,
        "focus_dim": 0, "chain_recurrent": True, "chain_hidden": 48,
        "prefix_recurrent": True, "prefix_scan_hidden": 36,
    }, {"claim": 0.25}),
    ("y_f0_ctx_ev", {
        "joint_mode": "chain", "chain_lags": 1, "num_dots": 1,
        "writes_per_dot": 4, "embed_dim": 36, "hidden_dim": 48,
        "focus_dim": 0, "chain_recurrent": True, "chain_hidden": 36,
        "chain_context": True, "chain_ctx_every_step": True,
    }, {"claim": 0.25}),
    ("y_f0_recent4", {
        "joint_mode": "chain", "chain_lags": 1, "num_dots": 1,
        "writes_per_dot": 4, "embed_dim": 36, "hidden_dim": 48,
        "focus_dim": 0, "chain_recurrent": True, "chain_hidden": 36,
        "prefix_recent": 4,
    }, {"claim": 0.25}),
    ("y_f0_pair8x16", {
        "joint_mode": "chain", "chain_lags": 1, "num_dots": 1,
        "writes_per_dot": 4, "embed_dim": 36, "hidden_dim": 48,
        "focus_dim": 0, "chain_recurrent": True, "chain_hidden": 36,
        "prefix_pair_rank": 8, "prefix_pair_out": 16,
    }, {"claim": 0.25}),
    ("y_f0_H64", {
        "joint_mode": "chain", "chain_lags": 1, "num_dots": 1,
        "writes_per_dot": 4, "embed_dim": 36, "hidden_dim": 64,
        "focus_dim": 0, "chain_recurrent": True, "chain_hidden": 36,
    }, {"claim": 0.25}),
    ("y_f0_e40H48", {
        "joint_mode": "chain", "chain_lags": 1, "num_dots": 1,
        "writes_per_dot": 4, "embed_dim": 40, "hidden_dim": 48,
        "focus_dim": 0, "chain_recurrent": True, "chain_hidden": 40,
    }, {"claim": 0.25}),
    # Arch6: build on arch5 best (y_f0_rec48_pref36: e36,H48,focus0,
    # chain_lags=1, chain_hidden=48, prefix_recurrent hp=36, 62,834 params).
    # All variants use claim=0.25, single dot, 4 writes, focus_dim=0.
    ("z_pref36_rec36", {
        "joint_mode": "chain", "chain_lags": 1, "num_dots": 1,
        "writes_per_dot": 4, "embed_dim": 36, "hidden_dim": 48,
        "focus_dim": 0, "chain_recurrent": True, "chain_hidden": 36,
        "prefix_recurrent": True, "prefix_scan_hidden": 36,
    }, {"claim": 0.25}),
    ("z_base_prefix_res", {
        "joint_mode": "chain", "chain_lags": 1, "num_dots": 1,
        "writes_per_dot": 4, "embed_dim": 36, "hidden_dim": 48,
        "focus_dim": 0, "chain_recurrent": True, "chain_hidden": 48,
        "prefix_recurrent": True, "prefix_scan_hidden": 36,
        "chain_prefix_residual": True,
    }, {"claim": 0.25}),
    ("z_base_prefix_step", {
        "joint_mode": "chain", "chain_lags": 1, "num_dots": 1,
        "writes_per_dot": 4, "embed_dim": 36, "hidden_dim": 48,
        "focus_dim": 0, "chain_recurrent": True, "chain_hidden": 48,
        "prefix_recurrent": True, "prefix_scan_hidden": 36,
        "chain_prefix_step": True,
    }, {"claim": 0.25}),
    ("z_unary05", {
        "joint_mode": "chain", "chain_lags": 1, "num_dots": 1,
        "writes_per_dot": 4, "embed_dim": 36, "hidden_dim": 48,
        "focus_dim": 0, "chain_recurrent": True, "chain_hidden": 48,
        "prefix_recurrent": True, "prefix_scan_hidden": 36,
        "chain_unary_scale": 0.5,
    }, {"claim": 0.25}),
    ("z_unary2", {
        "joint_mode": "chain", "chain_lags": 1, "num_dots": 1,
        "writes_per_dot": 4, "embed_dim": 36, "hidden_dim": 48,
        "focus_dim": 0, "chain_recurrent": True, "chain_hidden": 48,
        "prefix_recurrent": True, "prefix_scan_hidden": 36,
        "chain_unary_scale": 2.0,
    }, {"claim": 0.25}),
    ("z_pref48_rec36", {
        "joint_mode": "chain", "chain_lags": 1, "num_dots": 1,
        "writes_per_dot": 4, "embed_dim": 36, "hidden_dim": 48,
        "focus_dim": 0, "chain_recurrent": True, "chain_hidden": 36,
        "prefix_recurrent": True, "prefix_scan_hidden": 48,
    }, {"claim": 0.25}),
    ("z_e40_pair", {
        "joint_mode": "chain", "chain_lags": 1, "num_dots": 1,
        "writes_per_dot": 4, "embed_dim": 40, "hidden_dim": 48,
        "focus_dim": 0, "chain_recurrent": True, "chain_hidden": 40,
        "prefix_pair_rank": 8, "prefix_pair_out": 16,
    }, {"claim": 0.25}),
    ("z_pref36_conv1", {
        "joint_mode": "chain", "chain_lags": 1, "num_dots": 1,
        "writes_per_dot": 4, "embed_dim": 36, "hidden_dim": 48,
        "focus_dim": 0, "chain_recurrent": True, "chain_hidden": 36,
        "prefix_recurrent": True, "prefix_scan_hidden": 36,
        "prefix_conv_layers": 1, "prefix_conv_kernel": 3,
        "prefix_conv_bidir": True,
    }, {"claim": 0.25}),
    ("z_both_res_step", {
        "joint_mode": "chain", "chain_lags": 1, "num_dots": 1,
        "writes_per_dot": 4, "embed_dim": 36, "hidden_dim": 48,
        "focus_dim": 0, "chain_recurrent": True, "chain_hidden": 48,
        "prefix_recurrent": True, "prefix_scan_hidden": 36,
        "chain_prefix_residual": True, "chain_prefix_step": True,
    }, {"claim": 0.25}),
    # Arch7: exploit arch6 best z_base_prefix_step (3.2123, 62,834 params)
    # with capacity reallocations and extra prefix/context knobs. All use
    # chain_prefix_step=True, e36 unless noted, focus_dim=0, claim=0.25.
    ("w_step_prefix_lag1", {
        "joint_mode": "chain", "chain_lags": 1, "num_dots": 1,
        "writes_per_dot": 4, "embed_dim": 36, "hidden_dim": 48,
        "focus_dim": 0, "chain_recurrent": True, "chain_hidden": 48,
        "prefix_recurrent": True, "prefix_scan_hidden": 36,
        "chain_prefix_step": True, "prefix_lags": 1,
    }, {"claim": 0.25}),
    ("w_step_ch44_ctx8", {
        "joint_mode": "chain", "chain_lags": 1, "num_dots": 1,
        "writes_per_dot": 4, "embed_dim": 36, "hidden_dim": 48,
        "focus_dim": 0, "chain_recurrent": True, "chain_hidden": 44,
        "prefix_recurrent": True, "prefix_scan_hidden": 36,
        "chain_prefix_step": True, "chain_context": True,
        "chain_context_rank": 8,
    }, {"claim": 0.25}),
    ("w_step_ch56_H45", {
        "joint_mode": "chain", "chain_lags": 1, "num_dots": 1,
        "writes_per_dot": 4, "embed_dim": 36, "hidden_dim": 45,
        "focus_dim": 0, "chain_recurrent": True, "chain_hidden": 56,
        "prefix_recurrent": True, "prefix_scan_hidden": 36,
        "chain_prefix_step": True,
    }, {"claim": 0.25}),
    ("w_step_ch64_H40", {
        "joint_mode": "chain", "chain_lags": 1, "num_dots": 1,
        "writes_per_dot": 4, "embed_dim": 36, "hidden_dim": 40,
        "focus_dim": 0, "chain_recurrent": True, "chain_hidden": 64,
        "prefix_recurrent": True, "prefix_scan_hidden": 36,
        "chain_prefix_step": True,
    }, {"claim": 0.25}),
    ("w_step_lags2_H42", {
        "joint_mode": "chain", "chain_lags": 2, "num_dots": 1,
        "writes_per_dot": 4, "embed_dim": 36, "hidden_dim": 42,
        "focus_dim": 0, "chain_recurrent": True, "chain_hidden": 48,
        "prefix_recurrent": True, "prefix_scan_hidden": 36,
        "chain_prefix_step": True,
    }, {"claim": 0.25}),
    ("w_step_pair4x8", {
        "joint_mode": "chain", "chain_lags": 1, "num_dots": 1,
        "writes_per_dot": 4, "embed_dim": 36, "hidden_dim": 48,
        "focus_dim": 0, "chain_recurrent": True, "chain_hidden": 48,
        "prefix_recurrent": True, "prefix_scan_hidden": 36,
        "chain_prefix_step": True, "prefix_pair_rank": 4,
        "prefix_pair_out": 8,
    }, {"claim": 0.25}),
    ("w_step_pair8x8_H47", {
        "joint_mode": "chain", "chain_lags": 1, "num_dots": 1,
        "writes_per_dot": 4, "embed_dim": 36, "hidden_dim": 47,
        "focus_dim": 0, "chain_recurrent": True, "chain_hidden": 48,
        "prefix_recurrent": True, "prefix_scan_hidden": 36,
        "chain_prefix_step": True, "prefix_pair_rank": 8,
        "prefix_pair_out": 8,
    }, {"claim": 0.25}),
    ("w_step_e40_ch48", {
        "joint_mode": "chain", "chain_lags": 1, "num_dots": 1,
        "writes_per_dot": 4, "embed_dim": 40, "hidden_dim": 48,
        "focus_dim": 0, "chain_recurrent": True, "chain_hidden": 48,
        "chain_prefix_step": True,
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
            shutil.copy2(src, f"/kaggle/working/results/gpu_diag_{name}{suffix}")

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
            shutil.copy2(src, f"/kaggle/working/results/gpu_diag_baseline{suffix}")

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
json.dump(summary, open("/kaggle/working/results/gpu_diag_summary.json", "w"), indent=2)
json.dump(manifest, open("/kaggle/working/results/gpu_diag_pilot_manifest.json", "w"), indent=2)
shutil.copy2(os.path.join(WORK, "ubm.json"), "/kaggle/working/results/gpu_diag_ubm.json")
print(json.dumps(summary, indent=2), flush=True)
print("GPU_DIAG_DONE", flush=True)
