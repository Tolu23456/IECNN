# P04 where does the skill come from?
# Train four variants for 5,000 steps each on the same enwik8 protocol and
# score every best checkpoint on all non-overlapping blocks of the 500 KB val
# slice (94,418 blocks). A full (chain, dot beliefs), B readout only (chain,
# uniform unary), C dots only (factorized), D chain with a single frozen
# train-unigram unary. For A also score the chain law after every round.
import glob
import hashlib
import json
import os
import platform
import shutil
import sys
import time

KERNEL_START = time.time()
WORK = "/tmp/iecnn_work/p04_skill"
os.makedirs(WORK, exist_ok=True)
os.makedirs("/kaggle/working/results", exist_ok=True)

if not torch.cuda.is_available():
    raise SystemExit("P04 requires a CUDA T4 kernel; no CUDA device visible")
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
EVAL_BLOCKS = 94418
EVAL_BATCH = 256
SEED = 0
MAX_PARAMS = 64316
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
manifest["p04_skill"] = {
    "purpose": "P04 separate dot beliefs, settlement rounds and chain readout",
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
    "eval_blocks": EVAL_BLOCKS,
    "eval_batch_size": EVAL_BATCH,
}
if manifest.get("ubm", {}).get("training_fingerprint") != EXPECTED_UBM_FP:
    raise SystemExit(
        "UBM fingerprint mismatch: "
        + str(manifest.get("ubm", {}).get("training_fingerprint"))
    )
if manifest["ubm"].get("vocab_size") != 543:
    raise SystemExit("UBM vocab mismatch: " + str(manifest["ubm"].get("vocab_size")))

from iecnn.torch_model import IECNN, IECNNConfig  # noqa: E402
from iecnn.train import evaluate, frozen_unigram_logp  # noqa: E402
from iecnn.ubm import UBM  # noqa: E402

ubm_path = os.path.join(WORK, "ubm.json")
ubm = UBM.load(ubm_path)
train_tokens = ubm.encode(open(train_slice, "rb").read())
val_tokens = ubm.encode(open(val_slice, "rb").read())
train_tokens_t = torch.tensor(train_tokens, dtype=torch.long)
val_tokens_t = torch.tensor(val_tokens, dtype=torch.long, device=DEVICE_ARG)
block_size = 4
full_val_blocks = max(0, (len(val_tokens) - block_size) // block_size + 1)
print("encoded train tokens:", len(train_tokens), "encoded val tokens:",
      len(val_tokens), "full non-overlapping blocks:", full_val_blocks, flush=True)
if full_val_blocks != EVAL_BLOCKS:
    raise SystemExit(
        f"unexpected full-val block count {full_val_blocks} != {EVAL_BLOCKS}"
    )

run_dir = os.path.join(WORK, "runs")
os.makedirs(run_dir, exist_ok=True)
records_dir = "/kaggle/working/results"
VARIANTS = [
    ("A_full", "configs/g4open/p04_a_full.json", True),
    ("B_readout_only", "configs/g4open/p04_b_readout_only.json", False),
    ("C_dots_only", "configs/g4open/p04_c_dots_only.json", False),
    ("D_unigram_unary", "configs/g4open/p04_d_unigram_unary.json", False),
]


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


runs = {}
for variant, cfg_rel, record_rounds in VARIANTS:
    cfg_path = os.path.join(ROOT, cfg_rel)
    cfg_record_path = os.path.join(records_dir, f"p04_{variant}.config.json")
    shutil.copy2(cfg_path, cfg_record_path)
    out_path = os.path.join(run_dir, f"p04_{variant}.pt")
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
    metrics_record_path = os.path.join(records_dir, f"p04_{variant}.metrics.json")
    shutil.copy2(rec_path, metrics_record_path)
    if rec["train_config"].get("steps_completed") != STEPS:
        raise SystemExit(f"{variant} completed fewer than {STEPS} steps")
    if rec["train_config"].get("stop_reason") != "steps":
        raise SystemExit(f"{variant} stop_reason != steps")

    best_path = out_path[:-3] + ".best.pt"
    model, cfg, ckpt = load_best_iecnn(best_path)
    params = sum(p.numel() for p in model.parameters())
    if params > MAX_PARAMS:
        raise SystemExit(f"{variant} params {params} > {MAX_PARAMS}")
    unigram_verified = None
    if cfg.unary_source == "unigram":
        expected_logp = frozen_unigram_logp(
            train_tokens_t, ubm.vocab_size
        ).to(torch.float32)
        unigram_verified = bool(torch.allclose(
            model.unigram_logp.cpu(), expected_logp, atol=1e-6
        ))
        if not unigram_verified:
            raise SystemExit(f"{variant} frozen unigram buffer mismatch")

    t_eval = time.time()
    full = evaluate(
        model, val_tokens_t, ubm, cfg,
        batch_size=EVAL_BATCH, max_blocks=None, device=DEVICE_ARG,
        record_round_bpb=record_rounds,
    )
    full_eval_sec = time.time() - t_eval
    if full.get("blocks") != EVAL_BLOCKS:
        raise SystemExit(f"{variant} full-val blocks {full.get('blocks')} != {EVAL_BLOCKS}")
    if record_rounds:
        if len(full.get("round_bpb", [])) != cfg.max_rounds:
            raise SystemExit(f"{variant} missing per-round bpb")
        final_round_gap = abs(full["round_bpb"][-1] - full["bpb"])
        if final_round_gap > 1e-6:
            raise SystemExit(
                f"{variant} final round bpb differs from bpb by {final_round_gap}"
            )
    else:
        final_round_gap = None

    full_rec = {
        "run": f"p04_{variant}",
        "variant": variant,
        "seed": SEED,
        "params": params,
        "model_config": rec.get("model_config"),
        "loss_config": rec.get("loss_config"),
        "steps_completed": rec["train_config"].get("steps_completed"),
        "stop_reason": rec["train_config"].get("stop_reason"),
        "best_step": rec["best_step"],
        "training_best_bpb_fullval": rec["best_bpb"],
        "training_best_metrics": rec["best_metrics"],
        "frozen_unigram": rec.get("frozen_unigram"),
        "frozen_unigram_verified": unigram_verified,
        "full_eval_batch_size": EVAL_BATCH,
        "full_val": full,
        "full_eval_elapsed_sec": full_eval_sec,
        "train_wall_sec": wall_sec,
        "train_elapsed_sec": rec.get("train_elapsed_sec"),
        "final_round_minus_bpb": final_round_gap,
        "config_record_file": os.path.basename(cfg_record_path),
        "metrics_record_file": os.path.basename(metrics_record_path),
    }
    full_rec_path = os.path.join(records_dir, f"p04_{variant}.fullval.json")
    save_json(full_rec_path, full_rec)

    runs[variant] = {
        "role": variant,
        "bpb": float(full["bpb"]),
        "unary_bpb": float(full["unary_bpb"]),
        "per_spot_bpb": full.get("per_spot_bpb"),
        "per_spot_unary_bpb": full.get("per_spot_unary_bpb"),
        "accuracy": float(full["accuracy"]),
        "settle_rate": float(full["settle_rate"]),
        "mean_belief_entropy": full.get("mean_belief_entropy"),
        "blocks": full.get("blocks"),
        "bytes": full.get("bytes"),
        "params": int(params),
        "steps_completed": int(rec["train_config"].get("steps_completed", 0)),
        "stop_reason": rec["train_config"].get("stop_reason"),
        "best_step": int(rec["best_step"]),
        "wall_sec": wall_sec,
        "train_elapsed_sec": rec.get("train_elapsed_sec"),
        "full_eval_elapsed_sec": full_eval_sec,
        "unigram_verified": unigram_verified,
        "final_round_minus_bpb": final_round_gap,
        "config_file": cfg_record_path,
        "metrics_file": metrics_record_path,
        "fullval_file": full_rec_path,
    }
    if record_rounds:
        runs[variant]["rounds_recorded"] = full.get("rounds_recorded")
        runs[variant]["round_bpb"] = full.get("round_bpb")
        runs[variant]["round_unary_bpb"] = full.get("round_unary_bpb")
        runs[variant]["round_per_spot_bpb"] = full.get("round_per_spot_bpb")
        runs[variant]["round_per_spot_unary_bpb"] = full.get(
            "round_per_spot_unary_bpb"
        )
    print("P04 variant done:", json.dumps(runs[variant], indent=2), flush=True)

a = runs["A_full"]["bpb"]
b = runs["B_readout_only"]["bpb"]
c = runs["C_dots_only"]["bpb"]
d = runs["D_unigram_unary"]["bpb"]
contributions = {
    "dots_beliefs_full_minus_readout_only": {
        "formula": "A_full.bpb - B_readout_only.bpb",
        "bpb": a - b,
    },
    "chain_readout_full_minus_dots_only": {
        "formula": "A_full.bpb - C_dots_only.bpb",
        "bpb": a - c,
    },
    "frozen_unigram_benefit_readout_only_minus_unigram_chain": {
        "formula": "B_readout_only.bpb - D_unigram_unary.bpb",
        "bpb": b - d,
    },
    "dots_above_frozen_unigram_chain_full_minus_unigram_chain": {
        "formula": "A_full.bpb - D_unigram_unary.bpb",
        "bpb": a - d,
    },
}

summary = {
    "prompt": "P04 where does the skill come from",
    "dataset": "enwik8",
    "accelerator": "cuda",
    "device": DEVICE_ARG,
    "device_name": DEVICE_NAME,
    "environment": ENV_INFO,
    "seed": SEED,
    "steps_requested": STEPS,
    "batch_size": BATCH,
    "eval_blocks_requested": EVAL_BLOCKS,
    "eval_batch_size": EVAL_BATCH,
    "pilot_train_bytes": TRAIN_BYTES,
    "pilot_val_bytes": VAL_BYTES,
    "ubm_trained_on_bytes": UBM_BYTES,
    "ubm_vocab": manifest["ubm"]["vocab_size"],
    "ubm_fingerprint": manifest["ubm"]["training_fingerprint"],
    "encoded_train_tokens": len(train_tokens),
    "encoded_val_tokens": len(val_tokens),
    "full_val_blocks": full_val_blocks,
    "variants": runs,
    "contributions": contributions,
    "total_kernel_sec": time.time() - KERNEL_START,
}
save_json(os.path.join(records_dir, "p04_skill_summary.json"), summary)
save_json(os.path.join(records_dir, "p04_skill_manifest.json"), manifest)
shutil.copy2(ubm_path, os.path.join(records_dir, "p04_skill_ubm.json"))
print(json.dumps(summary, indent=2), flush=True)
print("P04_SKILL_DONE", flush=True)
