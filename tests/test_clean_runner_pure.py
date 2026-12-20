"""Torch-free tests for clean runner/emitter setup and guardrails."""
from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pytest

from config import load_config
from diagnostics.clean_lane import _parse_max_chars, _resolve_text
from scripts.clean_runner import (
    CLEAN_BIG_SPLIT,
    artifact_inventory,
    build_parser,
    prepare_big_corpus_checked,
    validate_clean_config,
    verify_big_split,
    verify_prepared,
    verify_raw_big,
    verify_vocab,
)
from scripts.mk_clean_kernel import (REQUIRED_SOURCES, render_kernel,
                                    write_kernel)


# ---------------------------------------------------------------------------
# config / vocab / split / raw-corpus guards
# ---------------------------------------------------------------------------
def test_validate_clean_config_requires_iecnn_clean_big():
    cfg = load_config("configs/clean_ubm_single.yaml")
    validate_clean_config(cfg)
    bad = json.loads(json.dumps(cfg))
    bad["model"]["clean_mode"] = False
    with pytest.raises(ValueError, match="clean_mode"):
        validate_clean_config(bad)
    bad = json.loads(json.dumps(cfg))
    bad["data"]["corpus"] = "v0"
    with pytest.raises(ValueError, match="data.corpus: big"):
        validate_clean_config(bad)
    bad = json.loads(json.dumps(cfg))
    bad["model"]["kind"] = "transformer"
    with pytest.raises(ValueError, match="kind='iecnn'"):
        validate_clean_config(bad)


def test_verify_vocab_checks_path_and_sha(tmp_path):
    vocab = tmp_path / "vocab.json"
    vocab.write_text('{"bases": ["a"]}', encoding="utf-8")
    digest = hashlib.sha256(vocab.read_bytes()).hexdigest()
    info = verify_vocab(tmp_path, "vocab.json", expected_sha=digest)
    assert info["sha256"] == digest
    assert info["bytes"] == vocab.stat().st_size
    assert Path(info["path"]) == vocab
    with pytest.raises(ValueError, match="VOCAB FINGERPRINT MISMATCH"):
        verify_vocab(tmp_path, "vocab.json", expected_sha="0" * 64)
    with pytest.raises(FileNotFoundError, match="vocab file not found"):
        verify_vocab(tmp_path, "missing.json")


def test_verify_raw_big_requires_all_tracked_books(tmp_path, monkeypatch):
    import data.prepare as prepare

    monkeypatch.setattr(prepare, "BOOKS", [(1, "one"), (2, "two")])
    raw = tmp_path / "data" / "raw_big"
    raw.mkdir(parents=True)
    (raw / "pg1.txt").write_text("a", encoding="utf-8")
    with pytest.raises(FileNotFoundError, match="pg2.txt"):
        verify_raw_big(tmp_path, "data")
    (raw / "pg2.txt").write_text("", encoding="utf-8")
    with pytest.raises(FileNotFoundError, match="pg2.txt"):
        verify_raw_big(tmp_path, "data")
    (raw / "pg2.txt").write_text("b", encoding="utf-8")
    info = verify_raw_big(tmp_path, "data")
    assert info["books"] == 2
    assert Path(info["raw_dir"]) == raw


def _synthetic_split(tmp_path):
    """Build a tiny valid split_info + files under tmp_path/data."""
    data = tmp_path / "data"
    data.mkdir()
    texts = {"train": "train text\n", "val": "oz\n", "test": "hd\n"}
    books = {"train": [3, 4], "val": [1], "test": [2]}
    parts = {}
    for name, text in texts.items():
        p = data / f"{name}.txt"
        p.write_text(text, encoding="utf-8")
        parts[name] = {
            "chars": len(text),
            "sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
            "books": books[name],
            "file": str(p),
        }
    info = {
        "split": {"held_out_by": "book",
                  "val_book_ids": [1], "test_book_ids": [2]},
        "n_books_total": 4,
        "parts": parts,
    }
    return info, parts, {"held_out_by": "book",
                         "val_book_ids": [1], "test_book_ids": [2]}


def test_verify_big_split_accepts_hashes_and_rejects_drift(tmp_path):
    info, parts, split = _synthetic_split(tmp_path)
    out = verify_big_split(info, tmp_path, expected_parts=parts,
                           expected_split=split, expected_n_books=4)
    assert set(out["parts"]) == {"train", "val", "test"}

    bad = json.loads(json.dumps(info))
    bad["parts"]["val"]["sha256"] = "0" * 64
    with pytest.raises(ValueError, match="SHA MISMATCH"):
        verify_big_split(bad, tmp_path, expected_parts=parts,
                         expected_split=split, expected_n_books=4)

    bad = json.loads(json.dumps(info))
    bad["parts"]["train"]["chars"] += 1
    with pytest.raises(ValueError, match="CHARS MISMATCH"):
        verify_big_split(bad, tmp_path, expected_parts=parts,
                         expected_split=split, expected_n_books=4)

    bad = json.loads(json.dumps(info))
    bad["split"]["test_book_ids"] = [9]
    with pytest.raises(ValueError, match="BIG SPLIT MISMATCH"):
        verify_big_split(bad, tmp_path, expected_parts=parts,
                         expected_split=split, expected_n_books=4)

    bad = json.loads(json.dumps(info))
    bad["parts"]["val"]["books"] = [9]
    with pytest.raises(ValueError, match="HELD-OUT BOOKS MISMATCH"):
        verify_big_split(bad, tmp_path, expected_parts=parts,
                         expected_split=split, expected_n_books=4)

    bad = json.loads(json.dumps(info))
    bad["parts"]["train"]["books"] = [2, 4]
    with pytest.raises(ValueError, match="duplicate book id across parts"):
        verify_big_split(bad, tmp_path, expected_parts=parts,
                         expected_split=split, expected_n_books=4)

    # verify_files checks the prepared file content on disk too.
    (tmp_path / "data" / "val.txt").write_text("changed\n", encoding="utf-8")
    with pytest.raises(ValueError, match="FILE SHA MISMATCH"):
        verify_big_split(info, tmp_path, expected_parts=parts,
                         expected_split=split, expected_n_books=4)
    verify_big_split(info, tmp_path, expected_parts=parts,
                     expected_split=split, expected_n_books=4,
                     verify_files=False)


def _write_prepared(tmp_path, *, clean=True, corpus="big"):
    vocab = tmp_path / "UBM" / "vocab_v3.json"
    vocab.parent.mkdir(parents=True)
    vocab.write_text('{"bases": ["a", "b"]}', encoding="utf-8")
    digest = hashlib.sha256(vocab.read_bytes()).hexdigest()
    info, parts, split = _synthetic_split(tmp_path)
    (tmp_path / "data" / "split_info.json").write_text(
        json.dumps(info), encoding="utf-8")
    cfg = {
        "model": {"kind": "iecnn", "clean_mode": clean},
        "data": {"corpus": corpus, "dir": "data"},
        "ubm": {"vocab_file": "UBM/vocab_v3.json"},
    }
    return cfg, digest, parts, split


def test_verify_prepared_checks_vocab_and_split_files(tmp_path):
    cfg, digest, parts, split = _write_prepared(tmp_path)
    out = verify_prepared(tmp_path, cfg, expected_vocab_sha=digest,
                          expected_parts=parts, expected_split=split,
                          expected_n_books=4)
    assert out["vocab"]["sha256"] == digest
    assert Path(out["data_dir"]) == tmp_path / "data"

    with pytest.raises(ValueError, match="VOCAB FINGERPRINT MISMATCH"):
        verify_prepared(tmp_path, cfg, expected_vocab_sha="0" * 64,
                        expected_parts=parts, expected_split=split,
                        expected_n_books=4)

    (tmp_path / "data" / "split_info.json").unlink()
    with pytest.raises(FileNotFoundError, match="split_info.json missing"):
        verify_prepared(tmp_path, cfg, expected_vocab_sha=digest,
                        expected_parts=parts, expected_split=split,
                        expected_n_books=4)


def test_prepare_big_corpus_checked_dispatches_prepare_all(
        tmp_path, monkeypatch):
    import data.prepare as prepare

    cfg, digest, parts, split = _write_prepared(tmp_path)
    monkeypatch.setattr(prepare, "BOOKS", [(1, "one"), (2, "two")])
    raw = tmp_path / "data" / "raw_big"
    raw.mkdir()
    for pg in (1, 2):
        (raw / f"pg{pg}.txt").write_text("x", encoding="utf-8")
    info = json.loads((tmp_path / "data" / "split_info.json").read_text())
    seen = {}

    def fake_prepare_all(c):
        seen.update(c)
        return info

    monkeypatch.setattr(prepare, "prepare_all", fake_prepare_all)
    out = prepare_big_corpus_checked(
        tmp_path, cfg, expected_vocab_sha=digest,
        expected_parts=parts, expected_split=split, expected_n_books=4)
    assert seen["data"]["corpus"] == "big"
    assert Path(seen["data_dir"]) == tmp_path / "data"
    assert out["raw_big"]["books"] == 2
    assert out["split"]["parts"]["val"]["chars"] == len("oz\n")


def test_prepare_big_corpus_checked_warms_token_caches_when_requested(
        tmp_path, monkeypatch):
    import data.prepare as prepare
    import scripts.clean_runner as runner

    cfg, digest, parts, split = _write_prepared(tmp_path)
    monkeypatch.setattr(prepare, "BOOKS", [(1, "one"), (2, "two")])
    raw = tmp_path / "data" / "raw_big"
    raw.mkdir()
    for pg in (1, 2):
        (raw / f"pg{pg}.txt").write_text("x", encoding="utf-8")
    info = json.loads((tmp_path / "data" / "split_info.json").read_text())
    monkeypatch.setattr(prepare, "prepare_all", lambda c: info)
    calls = {}

    def fake_warm(prepared, root, backend):
        calls["backend"] = backend
        calls["prepared_keys"] = set(prepared)
        return {"backend_used": backend, "parts": {}}

    monkeypatch.setattr(runner, "warm_token_caches", fake_warm)
    out = prepare_big_corpus_checked(
        tmp_path, cfg, expected_vocab_sha=digest,
        expected_parts=parts, expected_split=split, expected_n_books=4,
        tokenizer_backend="rust")
    assert calls["backend"] == "rust"
    assert "split" in calls["prepared_keys"]
    assert out["tokens"]["backend_used"] == "rust"

    args = build_parser().parse_args(["prepare", "--backend", "auto"])
    assert args.backend == "auto"


def test_prepare_all_big_dispatches_to_big_builder(monkeypatch):
    import data.prepare as prepare

    sentinel = {"big": True}
    called = {}
    monkeypatch.setattr(prepare, "prepare_big_corpus",
                        lambda cfg: called.setdefault("cfg", cfg) and sentinel)
    assert prepare.prepare_all({"data": {"corpus": "big"}}) is sentinel
    assert called["cfg"]["data"]["corpus"] == "big"


def test_artifact_inventory_lists_expected_artifacts(tmp_path):
    (tmp_path / "run").mkdir()
    (tmp_path / "results").mkdir()
    (tmp_path / "prepare_manifest.json").write_text("{}", encoding="utf-8")
    (tmp_path / "full_val.json").write_text("{}", encoding="utf-8")
    (tmp_path / "run" / "summary.json").write_text("{}", encoding="utf-8")
    (tmp_path / "results" / "train_clean_seed0.csv").write_text(
        "step\n1\n", encoding="utf-8")
    inv = artifact_inventory(tmp_path)
    paths = {e["path"] for e in inv}
    assert "prepare_manifest.json" in paths
    assert "full_val.json" in paths
    assert "run/summary.json" in paths
    assert "results/train_clean_seed0.csv" in paths
    assert all(e["bytes"] > 0 for e in inv)


def test_clean_lane_resolve_text_and_max_chars(tmp_path):
    val = tmp_path / "val.txt"
    val.write_text("hello", encoding="utf-8")
    assert _resolve_text({}, "inline", str(val)) == "inline"
    assert _resolve_text({"data": {"val_file": str(val)}}, None, None) == "hello"
    assert _resolve_text({}, None, str(val)) == "hello"
    with pytest.raises(FileNotFoundError, match="validation text"):
        _resolve_text({"data": {"val_file": str(tmp_path / "nope.txt")}},
                      None, None)
    assert _parse_max_chars("0") is None
    assert _parse_max_chars("full") is None
    assert _parse_max_chars("123") == 123


# ---------------------------------------------------------------------------
# clean emitter guardrails
# ---------------------------------------------------------------------------
def test_clean_kernel_emitter_bakes_clean_guards(tmp_path):
    out = tmp_path / "kernel"
    repo = Path(__file__).resolve().parents[1]
    subprocess.run(
        [sys.executable, str(repo / "scripts" / "mk_clean_kernel.py"),
         "clean-baseline", "1800", "0", str(out)],
        check=True, cwd=repo)
    src = (out / "iecnn_gpu.py").read_text(encoding="utf-8")
    meta = json.loads((out / "kernel-metadata.json").read_text())
    assert meta["id"] == "voidmaster000/iecnn-clean-baseline-gpu"
    assert meta["code_file"] == "iecnn_gpu.py"
    assert meta["enable_gpu"] == "true"

    assert 'REPO_DIR = "/tmp/iecnn"' in src
    assert 'W = "/kaggle/working"' in src
    assert "preflight(REPO_DIR" in src
    assert "run_bounded(" in src
    assert "scripts/clean_runner.py" in src
    assert "verify_prepared" in src
    assert "prepare_big_corpus_checked" in src
    assert "--resume" in src
    assert "CLEAN_STATUS" in src
    assert "ab_small.py" not in src
    assert "BUDGET = 1800" in src
    assert "PREP_BUDGET = 1800" in src
    assert "SEED = 0" in src
    assert "CONFIG = \"configs/clean_ubm_single.yaml\"" in src
    assert "SKIP_ABLATION = False" in src
    assert "SKIP_CONTROLS = False" in src
    # JSON booleans are not Python literals; the emitted script must run.
    assert "= true" not in src and "= false" not in src
    # The emitted kernel only publishes under W, never clones the repo there.
    assert 'cwd=os.path.join(W, "IECNN")' not in src


def test_emitted_preflight_sources_exist_in_repo(tmp_path):
    from scripts.preflight import preflight
    repo = Path(__file__).resolve().parents[1]
    work = tmp_path / "work"
    work.mkdir()
    preflight(str(repo), required=REQUIRED_SOURCES, working=str(work),
              max_files=100)
    assert all(len(entry) == 2 for entry in REQUIRED_SOURCES)


def test_render_kernel_rejects_bad_budget_and_leaves_no_placeholders():
    with pytest.raises(SystemExit):
        render_kernel(tag="t", budget_s="-1", seed=0)
    with pytest.raises(SystemExit):
        render_kernel(tag="t", budget_s="nope", seed=0)
    with pytest.raises(SystemExit):
        render_kernel(tag="t", budget_s="90", seed=0, dry_budget=0)
    src = render_kernel(tag="t", budget_s="90", seed=2,
                        diag_max_chars="full",
                        skip_ablation=True, skip_controls=True)
    assert "@@" not in src
    assert "BUDGET = 90" in src
    assert "SEED = 2" in src
    assert 'DIAG_MAX_CHARS = "full"' in src
    assert "SKIP_ABLATION = True" in src
    assert "SKIP_CONTROLS = True" in src


def test_write_kernel_creates_expected_layout(tmp_path):
    src = render_kernel(tag="x", budget_s=60, seed=1)
    meta = write_kernel(tmp_path / "k", src, "x")
    assert meta["id"] == "voidmaster000/iecnn-x-gpu"
    assert (tmp_path / "k" / "iecnn_gpu.py").read_text() == src
    assert json.loads((tmp_path / "k" / "kernel-metadata.json").read_text()) == meta
