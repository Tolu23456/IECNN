# enwik8 pilot on Kaggle (GPU if available): official 90/5/5 split from mounted dataset,
# train-only UBM on a recorded 200KB sample (pure-Python induction limit), matched
# IECNN/baseline runs at equal token/step budget, ablations, and 3 seeds for finalists.
import glob, hashlib, json, math, shutil

WORK = "/tmp/iecnn_work/enwik8"
os.makedirs(WORK, exist_ok=True)
os.makedirs("/kaggle/working/results", exist_ok=True)

# Locate the mounted raw enwik8 file.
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
STEPS = int(os.environ.get("ENWIK_STEPS", "300"))
BATCH = 16
EVAL_BLOCKS = 512
PILOT_TRAIN_BYTES = 1_000_000
PILOT_VAL_BYTES = 200_000

run([
    sys.executable, "scripts/prepare_enwik8.py",
    "--input", raw_path, "--out-dir", WORK,
    "--ubm-train-bytes", str(UBM_BYTES),
    "--max-compounds", "32", "--max-len", "6", "--min-occ", "3", "--mu", "2.0",
], check=True)

# Atomic-only UBM on the same training-only sample (ablation tokenizer).
train_sample = open(os.path.join(WORK, "train.bin"), "rb").read(UBM_BYTES)
sample_path = os.path.join(WORK, "ubm_train_sample.bin")
open(sample_path, "wb").write(train_sample)
run([
    sys.executable, "scripts/train_ubm.py", "train",
    "--input", sample_path, "--output", os.path.join(WORK, "ubm_atomic.json"),
    "--max-compounds", "0", "--max-len", "6", "--min-occ", "3", "--mu", "2.0",
], check=True)

# Pilot work caps (still within official train/val splits; test never read).
def _head(src, dst, n):
    with open(src, "rb") as f, open(dst, "wb") as g:
        g.write(f.read(n))

pilot_train = os.path.join(WORK, "pilot_train.bin")
pilot_val = os.path.join(WORK, "pilot_val.bin")
_head(os.path.join(WORK, "train.bin"), pilot_train, PILOT_TRAIN_BYTES)
_head(os.path.join(WORK, "val.bin"), pilot_val, PILOT_VAL_BYTES)
pilot_manifest = json.load(open(os.path.join(WORK, "manifest.json")))
pilot_manifest["pilot"] = {
    "purpose": "short enwik8 pilot for G4 observability; not a full-corpus benchmark",
    "pilot_train_bytes": PILOT_TRAIN_BYTES,
    "pilot_val_bytes": PILOT_VAL_BYTES,
    "ubm_trained_on_bytes": UBM_BYTES,
    "test_used": False,
    "pilot_train_sha256": hashlib.sha256(open(pilot_train, "rb").read()).hexdigest(),
    "pilot_val_sha256": hashlib.sha256(open(pilot_val, "rb").read()).hexdigest(),
}
from iecnn.ubm import UBM  # noqa: E402
for key, name in (("ubm_compound", "ubm.json"), ("ubm_atomic", "ubm_atomic.json")):
    tok = UBM.load(os.path.join(WORK, name))
    if key == "ubm_atomic":
        pilot_manifest["ubm_atomic"] = {
            "path": name, "vocab_size": tok.vocab_size, "atoms": len(tok.atoms),
            "compounds": len(tok.compounds),
            "training_fingerprint": tok.training_fingerprint,
            "config": tok.config, "trained_on_bytes": UBM_BYTES,
        }

from iecnn.torch_model import IECNN, IECNNConfig  # noqa: E402
from iecnn.baseline import count_parameters  # noqa: E402

base_cfg = json.load(open(os.path.join(ROOT, "configs/v0_tiny.json")))
V = UBM.load(os.path.join(WORK, "ubm.json")).vocab_size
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
print(f"IECNN params {ie_params}; matched baseline d={bd} h={bh} L={bl} ff={bff} params {bparams}", flush=True)

train_common = dict(
    batch_size=BATCH, steps=STEPS, lr=0.003, warmup=20,
    log_every=100, eval_every=150, eval_blocks=EVAL_BLOCKS, seed=0,
)
cfg_dir = os.path.join(WORK, "configs")
os.makedirs(cfg_dir, exist_ok=True)
run_dir = os.path.join(WORK, "runs")
os.makedirs(run_dir, exist_ok=True)

def write_ie_cfg(name, mutate=None, seed=0, atomic=False):
    import copy
    c = copy.deepcopy(base_cfg)
    c["train"] = dict(base_cfg["train"])
    c["train"].update(train_common)
    c["train"]["seed"] = seed
    if mutate:
        mutate(c)
    p = os.path.join(cfg_dir, f"{name}.json")
    json.dump(c, open(p, "w"), indent=2)
    ubm_path = os.path.join(WORK, "ubm_atomic.json" if atomic else "ubm.json")
    return p, ubm_path

def write_baseline_cfg(name, seed=0):
    c = {
        "model": {
            "embed_dim": bd, "num_heads": bh, "num_layers": bl,
            "dim_feedforward": bff, "context_length": context,
            "dropout": 0.0, "tie_embeddings": True, "seed": seed,
        },
        "train": {
            "prefix_window": base_cfg["model"]["prefix_window"],
            "block_size": base_cfg["model"]["block_size"],
            "batch_size": BATCH, "steps": STEPS, "lr": 0.003, "warmup": 20,
            "log_every": 100, "eval_every": 150, "eval_blocks": EVAL_BLOCKS, "seed": seed,
        },
    }
    p = os.path.join(cfg_dir, f"{name}.json")
    json.dump(c, open(p, "w"), indent=2)
    return p, os.path.join(WORK, "ubm.json")

def run_variant(name, kind, seed=0, atomic=False):
    if kind == "iecnn":
        mut = None
        if name.startswith("r1"):
            mut = lambda c: c["model"].__setitem__("max_rounds", 1)
        elif name.startswith("plain_average"):
            mut = lambda c: c["model"].__setitem__("merge_mode", "plain_average")
        elif name.startswith("no_cost"):
            mut = lambda c: c["loss"].__setitem__("cost", 0.0)
        elif name.startswith("no_bid_loss"):
            mut = lambda c: c["loss"].__setitem__("bid", 0.0)
        elif name.startswith("shared_dots"):
            mut = lambda c: c["model"].__setitem__("share_dot_weights", True)
        cfg_path, ubm_path = write_ie_cfg(name, mut, seed=seed, atomic=atomic)
        script = "scripts/train_iecnn.py"
    else:
        cfg_path, ubm_path = write_baseline_cfg(name, seed=seed)
        script = "scripts/train_baseline.py"
    out_path = os.path.join(run_dir, f"{name}.pt")
    run([
        sys.executable, script, "--config", cfg_path, "--ubm", ubm_path,
        "--train", pilot_train, "--val", pilot_val,
        "--out", out_path, "--device", "cuda" if torch.cuda.is_available() else "cpu",
    ], check=True)
    rec_path = out_path[:-3] + ".metrics.json"
    if os.path.exists(rec_path):
        shutil.copy2(rec_path, f"/kaggle/working/results/enwik8_{name}.metrics.json")
    return rec_path

results = {}
for name, kind, seed, atomic in [
    ("full_s0", "iecnn", 0, False),
    ("r1_s0", "iecnn", 0, False),
    ("plain_average_s0", "iecnn", 0, False),
    ("no_cost_s0", "iecnn", 0, False),
    ("no_bid_loss_s0", "iecnn", 0, False),
    ("shared_dots_s0", "iecnn", 0, False),
    ("atomic_full_s0", "iecnn", 0, True),
    ("baseline_s0", "baseline", 0, False),
    ("full_s1", "iecnn", 1, False),
    ("full_s2", "iecnn", 2, False),
    ("baseline_s1", "baseline", 1, False),
    ("baseline_s2", "baseline", 2, False),
]:
    rec_path = run_variant(name, kind, seed=seed, atomic=atomic)
    results[name] = json.load(open(rec_path))

summary = {
    "dataset": "enwik8",
    "split": "train 0..90MB, val 90..95MB (pilot caps recorded); test never used",
    "steps": STEPS, "batch_size": BATCH, "eval_blocks": EVAL_BLOCKS,
    "pilot_train_bytes": PILOT_TRAIN_BYTES, "pilot_val_bytes": PILOT_VAL_BYTES,
    "ubm_trained_on_bytes": UBM_BYTES,
    "ubm_vocab": V, "ubm_fingerprint": UBM.load(os.path.join(WORK, "ubm.json")).training_fingerprint,
    "iecnn_params": ie_params, "baseline_params": bparams,
    "baseline_config": {"embed_dim": bd, "num_heads": bh, "num_layers": bl, "dim_feedforward": bff},
    "results": {
        k: {
            "best_bpb": v["best_bpb"], "best_step": v.get("best_step"),
            "params": v["params"], "elapsed_sec": v.get("elapsed_sec"),
            "best_settle_rate": (v.get("best_metrics") or {}).get("settle_rate"),
            "best_mean_rounds": (v.get("best_metrics") or {}).get("mean_rounds"),
        }
        for k, v in results.items()
    },
}
json.dump(summary, open("/kaggle/working/results/enwik8_pilot_summary.json", "w"), indent=2)
shutil.copy2(os.path.join(WORK, "manifest.json"), "/kaggle/working/results/enwik8_manifest.json")
json.dump(pilot_manifest, open("/kaggle/working/results/enwik8_pilot_manifest.json", "w"), indent=2)
shutil.copy2(os.path.join(WORK, "ubm.json"), "/kaggle/working/results/enwik8_ubm.json")
shutil.copy2(os.path.join(WORK, "ubm_atomic.json"), "/kaggle/working/results/enwik8_ubm_atomic.json")
print(json.dumps(summary, indent=2), flush=True)
print("ENWIK8_PILOT_DONE", flush=True)
