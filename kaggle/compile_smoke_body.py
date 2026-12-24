# Validate torch.compile + fullgraph paths on CPU for IECNN dot-context hybrid
# and matched baseline using tiny synthetic data (no GPU quota consumed).
import json
import os
import shutil
import tempfile
from pathlib import Path

rc_test = run([sys.executable, "-m", "pytest", "-q"], check=False)
print("PYTEST_RC", rc_test, flush=True)

from iecnn.ubm import UBM

work = Path(tempfile.mkdtemp(prefix="compile_smoke_"))
raw = b"hello world this is a tiny language test " * 40
ubm = UBM.train(raw[:160], max_compounds=0)
ubm_path = work / "ubm.json"
ubm.save(ubm_path)
(work / "train.bin").write_bytes(raw)
(work / "val.bin").write_bytes(raw[:400])


def _run_case(name, script, cfg):
    cfg_path = work / f"{name}.json"
    cfg_path.write_text(json.dumps(cfg), encoding="utf-8")
    out = work / f"{name}.pt"
    cmd = [
        sys.executable, script,
        "--config", str(cfg_path), "--ubm", str(ubm_path),
        "--train", str(work / "train.bin"), "--val", str(work / "val.bin"),
        "--out", str(out), "--device", "cpu", "--steps", "3", "--seed", "0",
        "--compile", "--compile-fullgraph",
    ]
    print(f"=== {name} ===", flush=True)
    rc = run(cmd, check=False)
    print(f"CASE_RC {name} {rc}", flush=True)
    metrics = out.with_suffix(".metrics.json")
    if metrics.exists():
        rec = json.loads(metrics.read_text(encoding="utf-8"))
        tc = rec.get("train_config", {})
        print(
            "CASE_METRICS", name,
            "bpb", rec.get("best_bpb"),
            "compile", tc.get("compile"),
            "compile_requested", tc.get("compile_requested"),
            "compile_mode", tc.get("compile_mode"),
            "compile_fullgraph", tc.get("compile_fullgraph"),
            "compile_warmup_sec", tc.get("compile_warmup_sec"),
            "steps", tc.get("steps_completed"),
            flush=True,
        )
        shutil.copy2(metrics, f"/kaggle/working/results/compile_smoke_{name}.metrics.json")
    return rc


ie_cfg = {
    "model": {
        "vocab_size": int(ubm.vocab_size), "num_dots": 1, "block_size": 2,
        "prefix_window": 4, "max_rounds": 2, "writes_per_dot": 2,
        "embed_dim": 4, "hidden_dim": 4, "support_threshold": 0.5,
        "conflict_threshold": 0.5, "change_threshold": 0.2,
        "stable_rounds": 2, "joint_mode": "chain", "chain_lags": 0,
        "chain_attn": True, "chain_attn_layers": 1, "chain_attn_heads": 1,
        "chain_attn_ff": 8, "chain_attn_dot_ctx": True, "seed": 0,
    },
    "loss": {},
    "train": {
        "batch_size": 2, "steps": 3, "lr": 0.01, "warmup": 2,
        "log_every": 1, "eval_every": 3, "eval_blocks": 2, "compile": True,
        "compile_fullgraph": True,
    },
    "generation": {
        "prompts": ["hi"], "max_new_tokens": 2,
        "temperatures": [0.0],
    },
}

base_cfg = {
    "model": {
        "vocab_size": int(ubm.vocab_size), "embed_dim": 4, "num_heads": 1,
        "num_layers": 1, "dim_feedforward": 8, "context_length": 5,
        "dropout": 0.0, "tie_embeddings": True, "seed": 0,
    },
    "train": {
        "prefix_window": 4, "block_size": 2, "batch_size": 2, "steps": 3,
        "lr": 0.01, "warmup": 2, "log_every": 1, "eval_every": 3,
        "eval_blocks": 2, "compile": True, "compile_fullgraph": True,
    },
    "generation": {
        "prompts": ["hi"], "max_new_tokens": 2,
        "temperatures": [0.0],
    },
}

rc_ie = _run_case("ie_dotctx_compile_fullgraph", "scripts/train_iecnn.py", ie_cfg)
rc_base = _run_case(
    "baseline_compile_fullgraph", "scripts/train_baseline.py", base_cfg
)
print("COMPILE_SMOKE_DONE", int(rc_ie), int(rc_base), flush=True)
