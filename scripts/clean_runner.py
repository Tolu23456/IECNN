"""Clean UBM-lane runner phases for a GPU/CPU host.

This module is intentionally importable without PyTorch: the Kaggle kernel
uses it to prepare and verify the whole-book Gutenberg corpus, run a bounded
dry pass, train with resume, re-score full validation, run the UBM-aware
diagnostics report, and write a small artifact manifest.

Every phase works from the tracked ``data/raw_big`` files and the pinned
``UBM/vocab_v3.json`` fingerprint; nothing is downloaded and no output clone
is placed in the published work directory.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

CLEAN_VOCAB_FILE = "UBM/vocab_v3.json"
CLEAN_VOCAB_SHA256 = (
    "067fe1c268ae624f4c2b8f6e4d11b10fe43a0a7ba38ee40d0f4b28f83d4b27bd")
CLEAN_BIG_PARTS = {
    "train": {
        "chars": 38620418,
        "sha256": "971dc0f3bbeb08ed8d56a3db8dc1aea336e439e8c3140a618e9159622804ab58",
    },
    "val": {
        "chars": 207823,
        "sha256": "b94503186e6837374f04f190e3fb8f3c93f13f571069151546447d0e1fc3f95a",
    },
    "test": {
        "chars": 260911,
        "sha256": "e7a5cdc8c99c1996eb5f6dd2ca0bf05f0b7fa724240db36a36fddee62b6d49b2",
    },
}
CLEAN_BIG_SPLIT = {
    "held_out_by": "book",
    "val_book_ids": [55],
    "test_book_ids": [219, 1080, 1952],
}
CLEAN_BIG_BOOKS = 38
DEFAULT_CONFIG = "configs/clean_ubm_single.yaml"


def _resolve(path, root=REPO_ROOT) -> Path:
    p = Path(path)
    return p if p.is_absolute() else Path(root) / p


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _load_config(root, config_arg):
    from config import load_config
    path = _resolve(config_arg, root)
    if not path.is_file():
        raise FileNotFoundError(f"config not found: {path}")
    return load_config(path), path


def validate_clean_config(config: dict) -> None:
    """Refuse a runner launch whose config is outside the clean UBM lane."""
    m = config.get("model", {}) or {}
    if str(m.get("kind", "iecnn")) != "iecnn":
        raise ValueError(f"clean lane requires model.kind='iecnn', got {m.get('kind')!r}")
    if not bool(m.get("clean_mode", False)):
        raise ValueError("clean lane requires model.clean_mode: true")
    if str((config.get("data", {}) or {}).get("corpus", "v0")) != "big":
        raise ValueError("clean lane requires data.corpus: big")


def verify_vocab(root=REPO_ROOT, vocab_file=CLEAN_VOCAB_FILE,
                 expected_sha=CLEAN_VOCAB_SHA256) -> dict:
    p = _resolve(vocab_file, root)
    if not p.is_file():
        raise FileNotFoundError(f"vocab file not found: {p}")
    actual = sha256_file(p)
    if expected_sha and actual != expected_sha:
        raise ValueError(
            f"VOCAB FINGERPRINT MISMATCH: {vocab_file} hashes to {actual}, "
            f"expected {expected_sha}")
    return {"file": str(vocab_file), "path": str(p), "sha256": actual,
            "bytes": p.stat().st_size}


def verify_raw_big(root=REPO_ROOT, data_dir="data") -> dict:
    """Require all 38 tracked Gutenberg sources before prepare_all runs.

    If any file is missing, prepare_big_corpus would try to download it.
    The clean protocol is offline and pinned to the tracked raw tree.
    """
    from data.prepare import BOOKS
    dest = _resolve(data_dir, root)
    raw_dir = dest / "raw_big"
    missing, empty = [], []
    for pg_id, _title in BOOKS:
        p = raw_dir / f"pg{pg_id}.txt"
        if not p.is_file():
            missing.append(p.name)
        elif p.stat().st_size == 0:
            empty.append(p.name)
    if missing or empty:
        raise FileNotFoundError(
            f"data/raw_big is incomplete under {raw_dir}: "
            f"missing={missing[:5]} empty={empty[:5]}")
    return {"raw_dir": str(raw_dir), "books": len(BOOKS)}


def verify_big_split(info: dict, root=REPO_ROOT,
                     expected_parts=None,
                     expected_split=None,
                     expected_n_books=CLEAN_BIG_BOOKS,
                     verify_files: bool = True) -> dict:
    """Check split_info.json hashes, chars, whole-book split and files."""
    expected_parts = CLEAN_BIG_PARTS if expected_parts is None else expected_parts
    expected_split = CLEAN_BIG_SPLIT if expected_split is None else expected_split
    if not isinstance(info, dict):
        raise ValueError("split info must be a dict")
    split = info.get("split") or {}
    if expected_split:
        for key, val in expected_split.items():
            if split.get(key) != val:
                raise ValueError(
                    f"BIG SPLIT MISMATCH: split[{key!r}]={split.get(key)!r}, "
                    f"expected {val!r}")
    if expected_n_books is not None and info.get("n_books_total") != expected_n_books:
        raise ValueError(
            f"BIG SPLIT BOOK COUNT MISMATCH: {info.get('n_books_total')!r} "
            f"!= {expected_n_books}")
    parts = info.get("parts") or {}
    summary = {}
    seen_books = []
    for name, exp in expected_parts.items():
        entry = parts.get(name)
        if not isinstance(entry, dict):
            raise ValueError(f"split info missing part {name!r}")
        chars = int(entry.get("chars", -1))
        sha = str(entry.get("sha256", ""))
        if chars != int(exp["chars"]):
            raise ValueError(
                f"BIG SPLIT CHARS MISMATCH for {name}: {chars} != {exp['chars']}")
        if sha != exp["sha256"]:
            raise ValueError(
                f"BIG SPLIT SHA MISMATCH for {name}: {sha} != {exp['sha256']}")
        books = entry.get("books")
        want = (expected_split or {}).get(f"{name}_book_ids")
        if books is not None:
            if len(books) != len(set(books)):
                raise ValueError(f"BIG SPLIT duplicate book id inside {name}")
            seen_books.extend(books)
            if name in ("val", "test") and want is not None:
                if sorted(books) != sorted(want):
                    raise ValueError(
                        f"BIG SPLIT HELD-OUT BOOKS MISMATCH for {name}: "
                        f"{books!r} != {want!r}")
        elif name in ("val", "test") and want is not None:
            raise ValueError(
                f"BIG SPLIT held-out books missing for {name}: expected "
                f"{want!r}")
        fpath = entry.get("file")
        if verify_files and fpath:
            p = Path(fpath)
            if not p.is_absolute():
                p = Path(root) / p
            if not p.is_file():
                raise FileNotFoundError(f"prepared split file missing: {p}")
            actual = sha256_file(p)
            if actual != exp["sha256"]:
                raise ValueError(
                    f"BIG SPLIT FILE SHA MISMATCH for {name}: {actual} != "
                    f"{exp['sha256']}")
            text = p.read_text(encoding="utf-8")
            if len(text) != int(exp["chars"]):
                raise ValueError(
                    f"BIG SPLIT FILE CHARS MISMATCH for {name}: {len(text)} != "
                    f"{exp['chars']}")
        summary[name] = {"chars": chars, "sha256": sha,
                         "file": fpath, "books": books}
    if seen_books:
        if len(seen_books) != len(set(seen_books)):
            raise ValueError("BIG SPLIT duplicate book id across parts")
        if expected_n_books is not None and len(seen_books) != expected_n_books:
            raise ValueError(
                f"BIG SPLIT book list has {len(seen_books)} entries, "
                f"expected {expected_n_books}")
    return {"parts": summary, "split": split,
            "n_books_total": info.get("n_books_total")}


def _data_dir(root, config) -> Path:
    data_cfg = config.get("data", {}) or {}
    return _resolve(config.get("data_dir", data_cfg.get("dir", "data")), root)


def warm_token_caches(prepared: dict, root=REPO_ROOT,
                      backend: str = "python") -> dict:
    """Pre-tokenize prepared train/val/test splits into fingerprint-keyed caches.

    Uses one backend process for all cache misses (Rust framed batch when
    selected) and records the tokenizer fingerprint plus per-split token counts
    in the prepare manifest.
    """
    from data.dataset import tokenize_corpus_batch
    from UBM.fingerprint import tokenizer_fingerprint

    vocab_path = prepared["vocab"]["path"]
    data_dir = Path(prepared["data_dir"])
    fp = tokenizer_fingerprint(vocab_path)
    vocab_size = int(fp["vocab_bases"])
    names = ("train", "val", "test")
    texts = []
    sources = {}
    for name in names:
        entry = (prepared["split"]["parts"] or {}).get(name)
        if not entry or not entry.get("file"):
            raise ValueError(f"prepared split {name!r} has no file path")
        path = Path(entry["file"])
        if not path.is_absolute():
            path = Path(root) / path
        texts.append(path.read_text(encoding="utf-8"))
        sources[name] = str(path)

    batch = tokenize_corpus_batch(
        texts, vocab_size=vocab_size, cache_dir=str(data_dir),
        vocab_file=vocab_path, backend=backend)
    backend_info = batch["backend_info"]
    if backend_info is None and backend in ("rust", "auto"):
        # An all-cache-hit prepare with an explicit Rust request still proves
        # the requested backend matches the current runtime.
        from UBM.backend import UBMBackend

        backend_info = UBMBackend(vocab_path, backend=backend).describe()

    parts = {}
    for idx, name in enumerate(names):
        parts[name] = {
            "source_file": sources[name],
            "cache_file": batch["cache_files"][idx],
            "cache_hit": bool(batch["cache_hits"][idx]),
            "tokens": int(len(batch["arrays"][idx])),
        }
    return {
        "backend_requested": backend,
        "backend_used": (backend_info or {}).get("backend", "cache"),
        "backend_info": backend_info,
        "fingerprint": fp,
        "parts": parts,
    }


def prepare_big_corpus_checked(root=REPO_ROOT, config=None, *,
                               expected_vocab_sha=CLEAN_VOCAB_SHA256,
                               expected_parts=None,
                               expected_split=None,
                               expected_n_books=CLEAN_BIG_BOOKS,
                               tokenizer_backend: str | None = None) -> dict:
    """Prepare and verify the pinned whole-book UBM corpus via prepare_all.

    If ``tokenizer_backend`` is given (python, rust or auto), also warm the
    fingerprint-keyed token caches for train/val/test before training starts.
    """
    if config is None:
        raise ValueError("config is required")
    validate_clean_config(config)
    vocab = verify_vocab(
        root,
        (config.get("ubm", {}) or {}).get("vocab_file", CLEAN_VOCAB_FILE),
        expected_sha=expected_vocab_sha)
    data_dir = _data_dir(root, config)
    raw = verify_raw_big(root, data_dir)
    from data.prepare import prepare_all
    cfg_for_prepare = dict(config)
    cfg_for_prepare["data_dir"] = str(data_dir)
    old = os.getcwd()
    try:
        os.chdir(root)
        info = prepare_all(cfg_for_prepare)
    finally:
        os.chdir(old)
    split = verify_big_split(
        info, root, expected_parts=expected_parts,
        expected_split=expected_split, expected_n_books=expected_n_books)
    prepared = {"vocab": vocab, "raw_big": raw, "split": split,
                "split_info": info, "data_dir": str(data_dir)}
    if tokenizer_backend is not None:
        prepared["tokens"] = warm_token_caches(
            prepared, root, backend=tokenizer_backend)
    return prepared


def verify_prepared(root=REPO_ROOT, config=None, *,
                    expected_vocab_sha=CLEAN_VOCAB_SHA256,
                    expected_parts=None,
                    expected_split=None,
                    expected_n_books=CLEAN_BIG_BOOKS) -> dict:
    """Verify vocab + already-prepared split before train/eval/diagnostics."""
    if config is None:
        raise ValueError("config is required")
    validate_clean_config(config)
    vocab = verify_vocab(
        root,
        (config.get("ubm", {}) or {}).get("vocab_file", CLEAN_VOCAB_FILE),
        expected_sha=expected_vocab_sha)
    data_dir = _data_dir(root, config)
    info_path = data_dir / "split_info.json"
    if not info_path.is_file():
        raise FileNotFoundError(
            f"split_info.json missing at {info_path}; run the prepare phase")
    info = json.loads(info_path.read_text(encoding="utf-8"))
    split = verify_big_split(
        info, root, expected_parts=expected_parts,
        expected_split=expected_split, expected_n_books=expected_n_books)
    return {"vocab": vocab, "split": split, "split_info": info,
            "data_dir": str(data_dir)}


def artifact_inventory(work) -> list[dict]:
    work = Path(work)
    files = []
    for rel in ("prepare_manifest.json", "full_val.json",
                "clean_diagnostics.json", "run/summary.json",
                "run/config_used.json", "run/checkpoint.pt"):
        p = work / rel
        if p.is_file():
            files.append({"path": rel, "bytes": p.stat().st_size})
    results = work / "results"
    if results.is_dir():
        for p in sorted(results.iterdir()):
            if p.is_file():
                files.append({"path": str(p.relative_to(work)),
                              "bytes": p.stat().st_size})
    return files


def _write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=1), encoding="utf-8")


def _resolve_device(arg: str) -> str:
    if arg and arg != "auto":
        return arg
    import torch
    return "cuda" if torch.cuda.is_available() else "cpu"


def cmd_prepare(args) -> None:
    root = Path(args.repo_root).resolve()
    config, cfg_path = _load_config(root, args.config)
    backend = getattr(args, "backend", None) or os.environ.get(
        "CLEAN_UBM_BACKEND", os.environ.get("UBM_BACKEND", "python"))
    prepared = prepare_big_corpus_checked(
        root, config, tokenizer_backend=backend)
    manifest = {
        "phase": "prepare",
        "config": args.config,
        "config_path": str(cfg_path),
        "config_name": config.get("name"),
        "commit": _commit(root),
        "vocab": prepared["vocab"],
        "raw_big": prepared["raw_big"],
        "split": prepared["split"],
        "tokens": prepared.get("tokens"),
        "data_dir": prepared["data_dir"],
    }
    work = Path(args.work).resolve()
    _write_json(work / "prepare_manifest.json", manifest)
    print("CLEAN_PREP_OK " + json.dumps({
        "vocab_sha256": prepared["vocab"]["sha256"],
        "raw_big_books": prepared["raw_big"]["books"],
        "parts": {k: v["chars"] for k, v in prepared["split"]["parts"].items()},
        "tokenizer_backend": (prepared.get("tokens") or {}).get("backend_used"),
        "tokenizer_fingerprint": (
            (prepared.get("tokens") or {}).get("fingerprint") or {}).get("sha256"),
        "tokens": {
            k: v["tokens"]
            for k, v in ((prepared.get("tokens") or {}).get("parts") or {}).items()
        },
    }), flush=True)


def cmd_dry_run(args) -> None:
    root = Path(args.repo_root).resolve()
    config, _cfg_path = _load_config(root, args.config)
    verify_prepared(root, config)
    os.chdir(root)
    import torch
    from UBM import UBM
    from train.evaluate import evaluate_bpc, prepare_text
    from train.losses import main_loss, specialization_loss
    from train.train import build_model
    from utils import set_seed

    vocab_file = str(_resolve(
        (config.get("ubm", {}) or {}).get("vocab_file", CLEAN_VOCAB_FILE), root))
    ubm = UBM.load(vocab_file)
    set_seed(int(args.seed))
    device = torch.device(_resolve_device(args.device))
    model = build_model(config, len(ubm.bases)).to(device)
    # Deterministic dry pass: eval mode disables dot_dropout, which would
    # otherwise mask one dot at random in 10% of steps and make its gradient
    # legitimately None.  Backward still exercises the full graph.
    model.eval()
    data_cfg = config.get("data", {}) or {}
    val_path = _resolve(data_cfg.get("val_file", "data/val.txt"), root)
    val_text = val_path.read_text(encoding="utf-8")
    prepared = prepare_text(ubm, val_text)
    ids, _expand = prepared
    seq_len = int(data_cfg.get("seq_len", 256))
    t_len = min(seq_len, len(ids) - 1)
    if t_len < 2:
        raise SystemExit("dry run: validation text has too few UBM tokens")
    x = torch.tensor([ids[:t_len]], dtype=torch.long, device=device)
    y = torch.tensor([ids[1:1 + t_len]], dtype=torch.long, device=device)
    out = model(x, tau0=1.0, floor=0.0)
    loss = main_loss(out["final_log_probs"], y)
    tcfg = config.get("training", {}) or {}
    lam_s = float(tcfg.get("lambda_s", 0.0))
    if lam_s > 0:
        last_pass = out["per_pass_last_region"][-1]
        loss = loss + lam_s * specialization_loss(
            last_pass["state"], last_pass["weights"])
    if not torch.isfinite(loss):
        raise SystemExit("dry run: non-finite training loss")
    loss.backward()
    mcfg = config.get("model", {}) or {}
    dead = set()
    if not (bool(mcfg.get("use_cross_region", False))
            and int(mcfg.get("n_regions", 4)) > 1):
        dead.update(n for n, _ in model.named_parameters()
                    if n == "alpha_region" or n.startswith("region_gate."))
    if bool(mcfg.get("state_carry", False)):
        # LUG's diagonal gain parameter is allocated for checkpoint symmetry
        # but the exact carry scan does not use it.
        dead.update(n for n, _ in model.named_parameters()
                    if n.endswith(".dots.u_lug"))
    missing_grads = [n for n, p in model.named_parameters()
                     if p.requires_grad and p.grad is None and n not in dead]
    bad_grads = [n for n, p in model.named_parameters()
                 if p.grad is not None and not torch.isfinite(p.grad).all()]
    if missing_grads or bad_grads:
        raise SystemExit(
            f"dry run: bad gradients missing={missing_grads[:5]} "
            f"nonfinite={bad_grads[:5]}")

    # Every dot must receive a nonzero gradient (the clean lane relies on
    # all dots being trained, not on dead params or one silenced dot).
    last = model.regions[-1]
    n_dots = int(last.n_dots)
    dot_grad = torch.zeros(n_dots, dtype=torch.float64)
    for attr in ("w_k", "w_v"):
        p_ = getattr(last, attr, None)
        if (p_ is not None and p_.grad is not None and p_.dim() >= 1
                and p_.shape[0] == n_dots):
            dot_grad += (p_.grad.detach().abs().reshape(n_dots, -1)
                         .sum(1).double().cpu())
    for pname, p_ in last.dots.named_parameters():
        if "round_emb" in pname or p_.grad is None:
            continue
        g_ = p_.grad.detach()
        if g_.dim() >= 2 and g_.shape[1] == n_dots:
            dot_grad += (g_.abs().reshape(g_.shape[0], n_dots, -1)
                         .sum((0, 2)).double().cpu())
    if (not torch.isfinite(dot_grad).all()) or (dot_grad <= 0).any():
        raise SystemExit(
            f"dry run: missing/nonfinite dot gradients: "
            f"{dot_grad.tolist()}")
    eval_chars = int(tcfg.get("eval_chars", 12000))
    tiny_eval = evaluate_bpc(
        model, ubm, val_text, seq_len=seq_len,
        max_chars=min(eval_chars, 512), tau0=1.0, prepared=prepared)
    if not isinstance(tiny_eval, (int, float)) or tiny_eval != tiny_eval:
        raise SystemExit(f"dry run: bad eval bpc {tiny_eval!r}")
    print("CLEAN_DRY_OK " + json.dumps({
        "loss": round(float(loss.item()), 6),
        "val_bpc_512": round(float(tiny_eval), 6),
        "params": int(sum(p.numel() for p in model.parameters())),
        "seq_len": t_len,
        "dot_grad_l1": [round(float(v), 6) for v in dot_grad.tolist()],
        "unused_params": sorted(dead),
    }), flush=True)


def cmd_train(args) -> None:
    root = Path(args.repo_root).resolve()
    config, cfg_path = _load_config(root, args.config)
    verify_prepared(root, config)
    work = Path(args.work).resolve()
    os.chdir(root)
    from train.train import train_one
    out_dir = work / "run"
    csv_dir = work / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_dir.mkdir(parents=True, exist_ok=True)
    config.setdefault("training", {})["csv_dir"] = str(csv_dir)
    ckpt = out_dir / "checkpoint.pt"
    resume = bool(args.resume) or ckpt.exists()
    max_steps = args.max_steps
    summary = train_one(config, int(args.seed), out_dir,
                        max_steps=max_steps, resume=resume)
    print("CLEAN_TRAIN_DONE " + json.dumps({
        "steps_final": summary.get("steps_final"),
        "steps_target": summary.get("steps_target"),
        "best_val_bpc": summary.get("best_val_bpc"),
        "best_full_val_bpc": summary.get("best_full_val_bpc"),
        "stop_kind": summary.get("stop_kind"),
        "config_path": str(cfg_path),
    }), flush=True)


def _checkpoint_dir(args) -> Path:
    if getattr(args, "ckpt_dir", ""):
        p = Path(args.ckpt_dir)
        return p.resolve() if not p.is_absolute() else p
    return Path(args.work).resolve() / "run"


def cmd_eval(args) -> None:
    root = Path(args.repo_root).resolve()
    config, cfg_path = _load_config(root, args.config)
    prepared = verify_prepared(root, config)
    ckpt_dir = _checkpoint_dir(args)
    if not (ckpt_dir / "checkpoint.pt").is_file():
        raise FileNotFoundError(f"checkpoint missing: {ckpt_dir / 'checkpoint.pt'}")
    data_cfg = config.get("data", {}) or {}
    val_path = _resolve(data_cfg.get("val_file", "data/val.txt"), root)
    out = Path(args.work).resolve() / "full_val.json"
    cmd = [
        sys.executable, "-u", str(root / "scripts" / "eval_checkpoint.py"),
        "--ckpt-dir", str(ckpt_dir),
        "--vocab", prepared["vocab"]["path"],
        "--data", str(val_path),
        "--train-slice-chars", str(int(args.train_slice_chars)),
        "--out", str(out),
        "--config-fallback", str(cfg_path),
    ]
    env = dict(os.environ)
    env["PYTHONPATH"] = str(root) + os.pathsep + env.get("PYTHONPATH", "")
    proc = subprocess.run(cmd, cwd=str(root), env=env)
    if proc.returncode != 0:
        raise SystemExit(f"eval_checkpoint failed: {proc.returncode}")
    print("CLEAN_FULLVAL_OK " + str(out), flush=True)


def _parse_max_chars(value: str):
    if str(value).lower() in ("", "0", "none", "null", "full"):
        return None
    return int(value)


def cmd_diagnose(args) -> None:
    root = Path(args.repo_root).resolve()
    config, cfg_path = _load_config(root, args.config)
    prepared = verify_prepared(root, config)
    ckpt_dir = _checkpoint_dir(args)
    if not (ckpt_dir / "checkpoint.pt").is_file():
        raise FileNotFoundError(f"checkpoint missing: {ckpt_dir / 'checkpoint.pt'}")
    data_cfg = config.get("data", {}) or {}
    val_path = _resolve(data_cfg.get("val_file", "data/val.txt"), root)
    out = Path(args.work).resolve() / "clean_diagnostics.json"
    max_chars = _parse_max_chars(args.max_chars)
    cmd = [
        sys.executable, "-u", "-m", "diagnostics.clean_lane",
        "--ckpt", str(ckpt_dir),
        "--vocab", prepared["vocab"]["path"],
        "--text-file", str(val_path),
        "--out", str(out),
        "--device", _resolve_device(args.device),
        "--spectrum-rows", str(int(args.spectrum_rows)),
    ]
    # diagnostics.common.load_run prefers the checkpoint's config_used.json
    # (the exact merged config the run trained with).  Only fall back to the
    # validated runner config when that file is absent (e.g. an externally
    # supplied checkpoint), so we never silently rebuild with a different one.
    if not (ckpt_dir / "config_used.json").is_file():
        cmd += ["--config", str(cfg_path)]
    if max_chars is None:
        cmd += ["--max-chars", "0"]
    else:
        cmd += ["--max-chars", str(max_chars)]
    if args.skip_ablation:
        cmd.append("--skip-ablation")
    if args.skip_controls:
        cmd.append("--skip-controls")
    env = dict(os.environ)
    env["PYTHONPATH"] = str(root) + os.pathsep + env.get("PYTHONPATH", "")
    proc = subprocess.run(cmd, cwd=str(root), env=env)
    if proc.returncode != 0:
        raise SystemExit(f"diagnostics.clean_lane failed: {proc.returncode}")
    if not out.is_file():
        raise SystemExit(f"diagnostics did not write {out}")
    print("CLEAN_DIAG_OK " + str(out), flush=True)


def cmd_manifest(args) -> None:
    root = Path(args.repo_root).resolve()
    config, _cfg_path = _load_config(root, args.config)
    verify_prepared(root, config)
    work = Path(args.work).resolve()
    manifest = {
        "phase": "manifest",
        "tag": args.tag,
        "config": args.config,
        "config_name": config.get("name"),
        "seed": int(args.seed),
        "commit": _commit(root),
        "artifacts": artifact_inventory(work),
    }
    _write_json(work / "run_manifest.json", manifest)
    print("CLEAN_MANIFEST_OK " + json.dumps(
        {"files": [a["path"] for a in manifest["artifacts"]]}), flush=True)


def _commit(root) -> str:
    try:
        from scripts.preflight import commit_id
        return commit_id(str(root))
    except Exception:
        return "unknown"


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="phase", required=True)

    def common(p, seed=False):
        p.add_argument("--config", default=DEFAULT_CONFIG)
        p.add_argument("--work", default=os.environ.get(
            "CLEAN_WORK", "/kaggle/working"))
        p.add_argument("--repo-root", default=str(REPO_ROOT))
        p.add_argument("--tag", default=os.environ.get("CLEAN_TAG", "clean"))
        if seed:
            p.add_argument("--seed", type=int,
                           default=int(os.environ.get("CLEAN_SEED", "0")))

    p = sub.add_parser("prepare")
    common(p)
    p.add_argument(
        "--backend", default=os.environ.get(
            "CLEAN_UBM_BACKEND", os.environ.get("UBM_BACKEND", "python")),
        choices=("python", "rust", "auto"),
        help="tokenizer backend for cache warming (default: python/fallback)")
    p.set_defaults(func=cmd_prepare)

    p = sub.add_parser("dry-run")
    common(p, seed=True)
    p.add_argument("--device", default=os.environ.get("CLEAN_DEVICE", "auto"))
    p.set_defaults(func=cmd_dry_run)

    p = sub.add_parser("train")
    common(p, seed=True)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--max-steps", type=int, default=None)
    p.set_defaults(func=cmd_train)

    p = sub.add_parser("eval")
    common(p)
    p.add_argument("--ckpt-dir", default="")
    p.add_argument("--train-slice-chars", type=int, default=100_000)
    p.set_defaults(func=cmd_eval)

    p = sub.add_parser("diagnose")
    common(p)
    p.add_argument("--ckpt-dir", default="")
    p.add_argument("--device", default=os.environ.get("CLEAN_DEVICE", "auto"))
    p.add_argument("--max-chars", default=os.environ.get(
        "CLEAN_DIAG_MAX_CHARS", "0"))
    p.add_argument("--spectrum-rows", type=int, default=512)
    p.add_argument("--skip-ablation", action="store_true")
    p.add_argument("--skip-controls", action="store_true")
    p.set_defaults(func=cmd_diagnose)

    p = sub.add_parser("manifest")
    common(p, seed=True)
    p.set_defaults(func=cmd_manifest)
    return ap


def main(argv=None) -> None:
    args = build_parser().parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
