"""Emit a Kaggle kernel dir for the clean UBM lane.

The clean lane runs through ``scripts/clean_runner.py`` (prepare the pinned
whole-book Gutenberg corpus from the tracked ``data/raw_big`` tree, verify the
UBM v3 vocab and split fingerprints, dry-run one fwd/bwd + tiny val pass, train
with resume under a driver-side bound, re-score full validation, run the
UBM-aware diagnostics, and write an artifact manifest).  It deliberately never
routes through the byte-level ``scripts/ab_small.py`` protocol.

Usage:
  mk_clean_kernel.py <tag> <budget_s> <seed> <out_dir>

Env (baked into the emitted kernel so the run is self-describing):
  CLEAN_CONFIG          config path (default configs/clean_ubm_single.yaml)
  CLEAN_DRY_BUDGET      seconds bound for the dry-run phase (default 900)
  CLEAN_EVAL_BUDGET     seconds bound for full-val eval (default 1800)
  CLEAN_DIAG_BUDGET     seconds bound for diagnostics (default 3600)
  CLEAN_PREP_BUDGET     seconds bound for corpus prepare/verify (default 1800)
  CLEAN_DIAG_MAX_CHARS  diagnostics --max-chars (0/full = full validation)
  CLEAN_MAX_STEPS       optional --max-steps override for a bounded chunk
  CLEAN_SKIP_ABLATION   "1" skips drop-one/alone ablation in diagnostics
  CLEAN_SKIP_CONTROLS   "1" skips uniform/shuffle controls in diagnostics
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path


REQUIRED_SOURCES = [
    ("scripts/preflight.py", "def run_bounded"),
    ("scripts/clean_runner.py", "def cmd_prepare"),
    ("scripts/clean_runner.py", "def verify_prepared"),
    ("scripts/clean_runner.py", "def prepare_big_corpus_checked"),
    ("scripts/clean_runner.py", "def warm_token_caches"),
    ("diagnostics/clean_lane.py", "def run("),
    ("diagnostics/clean_metrics.py", "def routing_summary_from_moments"),
    ("data/prepare.py", "def prepare_all"),
    ("data/prepare.py", "def prepare_big_corpus"),
    ("data/dataset.py", "def tokenize_corpus_batch"),
    ("UBM/fingerprint.py", "def tokenizer_fingerprint"),
    ("UBM/unicode_profile.py", "def unicode_profile"),
    ("UBM/backend.py", "class UBMBackend"),
    ("models/region.py", "clean_mode"),
    ("configs/clean_ubm_single.yaml", "clean_mode: true"),
]


def _number_arg(value: str):
    try:
        f = float(value)
    except ValueError as exc:
        raise SystemExit(f"budget must be numeric: {value!r}") from exc
    if f <= 0:
        raise SystemExit(f"budget must be positive: {value!r}")
    return int(f) if f.is_integer() else f


TEMPLATE = '''"""Kaggle runner for the clean UBM lane (scripts/clean_runner.py phases).

The repository is cloned into /tmp/iecnn, never into /kaggle/working, so the
published output directory stays lean.  Every phase is bounded in the driver
through scripts.preflight.run_bounded; training always resumes from an
existing checkpoint.  The clean protocol is offline: data/raw_big supplies the
38 tracked Gutenberg books and clean_runner verifies the UBM v3 vocab hash,
the tracked split hashes and the whole-book held-out split before training.
"""
import json
import os
import subprocess
import sys

TAG = @@TAG@@
BUDGET = @@BUDGET@@
SEED = @@SEED@@
CONFIG = @@CONFIG@@
UBM_BACKEND = @@UBM_BACKEND@@
PREP_BUDGET = @@PREP_BUDGET@@
DRY_BUDGET = @@DRY_BUDGET@@
EVAL_BUDGET = @@EVAL_BUDGET@@
DIAG_BUDGET = @@DIAG_BUDGET@@
DIAG_MAX_CHARS = @@DIAG_MAX_CHARS@@
MAX_STEPS = @@MAX_STEPS@@
SKIP_ABLATION = @@SKIP_ABLATION@@
SKIP_CONTROLS = @@SKIP_CONTROLS@@

W = "/kaggle/working"
REPO_DIR = "/tmp/iecnn"
REPO = "https://github.com/Tolu23456/IECNN.git"


def sh(cmd, **kw):
    print("+", " ".join(cmd), flush=True)
    return subprocess.run(cmd, **kw)


def write_status(phase, exit_code, **extra):
    payload = {"tag": TAG, "phase": phase, "exit": exit_code, **extra}
    path = os.path.join(W, "clean_status.json")
    with open(path, "w") as f:
        json.dump(payload, f, indent=1)
    print("CLEAN_STATUS", json.dumps(payload), flush=True)


def main():
    os.makedirs(W, exist_ok=True)
    if not os.path.isdir(REPO_DIR):
        sh(["git", "clone", "--depth", "1", REPO, REPO_DIR], check=True)
    os.chdir(REPO_DIR)
    sh(["git", "pull", "--ff-only", "origin", "main"], check=False)
    sh(["git", "log", "--oneline", "-1"])

    sys.path.insert(0, REPO_DIR)
    from scripts.preflight import preflight, run_bounded
    _need = @@REQUIRED@@
    preflight(REPO_DIR, required=_need, working=W, max_files=100)

    sh([sys.executable, "-c",
        "import torch; p=torch.cuda.get_device_properties(0); "
        "print('GPU', torch.cuda.get_device_name(0), p.total_memory//2**30, 'GiB', "
        "'torch', torch.__version__)"])

    env = dict(os.environ)
    env["PYTHONPATH"] = REPO_DIR + os.pathsep + env.get("PYTHONPATH", "")
    env["CLEAN_WORK"] = W
    env["CLEAN_TAG"] = TAG
    env["CLEAN_SEED"] = str(SEED)
    if UBM_BACKEND:
        env["CLEAN_UBM_BACKEND"] = UBM_BACKEND
    if "CLEAN_DEVICE" not in env:
        env["CLEAN_DEVICE"] = "cuda"
    if DIAG_MAX_CHARS is not None:
        env["CLEAN_DIAG_MAX_CHARS"] = str(DIAG_MAX_CHARS)

    runner = os.path.join(REPO_DIR, "scripts", "clean_runner.py")
    base = [sys.executable, "-u", runner]
    common = ["--config", CONFIG, "--work", W, "--repo-root", REPO_DIR,
              "--tag", TAG]

    def phase(name, argv, seconds, required=True):
        print("=== CLEAN PHASE", name, flush=True)
        try:
            rc = run_bounded(base + argv + common, seconds, env=env)
        except SystemExit as exc:
            print("=== CLEAN PHASE OVERRAN", name, exc, flush=True)
            rc = 3
        write_status(name, rc)
        if rc != 0 and required:
            raise SystemExit(rc)
        return rc

    phase("prepare", ["prepare"], PREP_BUDGET)
    phase("dry-run", ["dry-run", "--seed", str(SEED)], DRY_BUDGET)

    train_argv = ["train", "--seed", str(SEED), "--resume"]
    if MAX_STEPS:
        train_argv += ["--max-steps", str(MAX_STEPS)]
    train_rc = phase("train", train_argv, BUDGET, required=False)

    ckpt_dir = os.path.join(W, "run")
    ckpt = os.path.join(ckpt_dir, "checkpoint.pt")
    if not os.path.isfile(ckpt):
        write_status("train", train_rc, checkpoint=False)
        raise SystemExit("no checkpoint after train phase; cannot evaluate")

    eval_rc = phase("eval", ["eval", "--ckpt-dir", ckpt_dir],
                    EVAL_BUDGET, required=False)
    diag_argv = ["diagnose", "--ckpt-dir", ckpt_dir,
                 "--spectrum-rows", "512"]
    if SKIP_ABLATION:
        diag_argv.append("--skip-ablation")
    if SKIP_CONTROLS:
        diag_argv.append("--skip-controls")
    diag_rc = phase("diagnose", diag_argv, DIAG_BUDGET, required=False)
    phase("manifest", ["manifest"], 300, required=False)

    write_status("done", 0, train=train_rc, eval=eval_rc,
                 diagnose=diag_rc, artifacts=sorted(os.listdir(W)))
    return 0 if (eval_rc == 0 and diag_rc == 0) else 1


if __name__ == "__main__":
    raise SystemExit(main())
'''


def _positive_int(value, name: str) -> int:
    try:
        v = int(value)
    except (TypeError, ValueError) as exc:
        raise SystemExit(f"{name} must be a positive integer: {value!r}") from exc
    if v <= 0:
        raise SystemExit(f"{name} must be positive: {value!r}")
    return v


def render_kernel(*, tag: str, budget_s, seed: int,
                  config: str = "configs/clean_ubm_single.yaml",
                  backend: str = "python",
                  prep_budget: int = 1800,
                  dry_budget: int = 900,
                  eval_budget: int = 1800,
                  diag_budget: int = 3600,
                  diag_max_chars="0",
                  max_steps: int = 0,
                  skip_ablation: bool = False,
                  skip_controls: bool = False) -> str:
    """Render the emitted kernel source (kept pure for torch-free tests)."""
    backend = str(backend).strip().lower()
    if backend not in ("python", "rust", "auto"):
        raise ValueError(
            f"backend must be python, rust or auto; got {backend!r}")
    replacements = {
        "@@REQUIRED@@": repr([tuple(x) for x in REQUIRED_SOURCES]),
        "@@TAG@@": json.dumps(str(tag)),
        "@@BUDGET@@": json.dumps(_number_arg(str(budget_s))),
        "@@SEED@@": json.dumps(int(seed)),
        "@@CONFIG@@": json.dumps(str(config)),
        "@@UBM_BACKEND@@": json.dumps(backend),
        "@@PREP_BUDGET@@": json.dumps(_positive_int(prep_budget, "prep_budget")),
        "@@DRY_BUDGET@@": json.dumps(_positive_int(dry_budget, "dry_budget")),
        "@@EVAL_BUDGET@@": json.dumps(_positive_int(eval_budget, "eval_budget")),
        "@@DIAG_BUDGET@@": json.dumps(_positive_int(diag_budget, "diag_budget")),
        "@@DIAG_MAX_CHARS@@": json.dumps(str(diag_max_chars)),
        "@@MAX_STEPS@@": json.dumps(int(max_steps)),
        # Python literals, not JSON booleans (json.dumps gives false/true).
        "@@SKIP_ABLATION@@": repr(bool(skip_ablation)),
        "@@SKIP_CONTROLS@@": repr(bool(skip_controls)),
    }
    src = TEMPLATE
    for key, val in replacements.items():
        src = src.replace(key, val)
    if "@@" in src:
        raise ValueError("unreplaced placeholder in clean kernel template")
    return src


def write_kernel(out_dir, src: str, tag: str) -> dict:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "iecnn_gpu.py").write_text(src, encoding="utf-8")
    meta = {
        "id": f"voidmaster000/iecnn-{tag}-gpu",
        "title": f"iecnn {tag} gpu",
        "code_file": "iecnn_gpu.py",
        "language": "python",
        "kernel_type": "script",
        "is_private": "true",
        "enable_gpu": "true",
        "enable_tpu": "false",
        "enable_internet": "true",
        "machine_shape": "",
        "dataset_sources": [],
        "competition_sources": [],
        "kernel_sources": [],
        "model_sources": [],
    }
    (out / "kernel-metadata.json").write_text(json.dumps(meta), encoding="utf-8")
    return meta


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("tag")
    ap.add_argument("budget_s")
    ap.add_argument("seed", type=int)
    ap.add_argument("out_dir")
    args = ap.parse_args(argv)
    tag = args.tag
    src = render_kernel(
        tag=tag,
        budget_s=args.budget_s,
        seed=args.seed,
        config=os.environ.get("CLEAN_CONFIG", "configs/clean_ubm_single.yaml"),
        backend=os.environ.get("CLEAN_UBM_BACKEND",
                               os.environ.get("UBM_BACKEND", "python")),
        prep_budget=int(os.environ.get("CLEAN_PREP_BUDGET", "1800")),
        dry_budget=int(os.environ.get("CLEAN_DRY_BUDGET", "900")),
        eval_budget=int(os.environ.get("CLEAN_EVAL_BUDGET", "1800")),
        diag_budget=int(os.environ.get("CLEAN_DIAG_BUDGET", "3600")),
        diag_max_chars=os.environ.get("CLEAN_DIAG_MAX_CHARS", "0"),
        max_steps=int(os.environ.get("CLEAN_MAX_STEPS", "0")),
        skip_ablation=os.environ.get("CLEAN_SKIP_ABLATION", "") == "1",
        skip_controls=os.environ.get("CLEAN_SKIP_CONTROLS", "") == "1",
    )
    meta = write_kernel(args.out_dir, src, tag)
    print("wrote", args.out_dir, "id", meta["id"])


if __name__ == "__main__":
    main()
