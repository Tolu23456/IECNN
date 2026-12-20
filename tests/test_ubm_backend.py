"""Fingerprint, Rust backend validation, and token-cache integration tests.

Pure tokenizer/data tests (no torch): they build the std-only Rust binary when
available and verify parity, fail-loud mismatch handling, cache reuse, and the
clean-lane prepare warming path.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest

from UBM import UBM, tokenizer_fingerprint, unicode_profile
from UBM.backend import (
    FingerprintMismatch,
    UBMBackend,
    rust_fingerprint,
)

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "UBM" / "Cargo.toml"
VOCAB_V3 = ROOT / "UBM" / "vocab_v3.json"


def _build_binary() -> Path:
    override = os.environ.get("UBM_RS_BIN")
    if override:
        path = Path(override)
        if not path.is_file():
            pytest.fail(f"UBM_RS_BIN does not exist: {path}")
        return path
    cargo = shutil.which("cargo")
    if not cargo or not shutil.which("rustc"):
        pytest.skip("cargo/rustc unavailable; skipping Rust UBM backend tests")
    proc = subprocess.run(
        [cargo, "build", "--quiet", "--offline", "--manifest-path", str(MANIFEST)],
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        pytest.fail(f"cargo build failed:\n{proc.stdout}\n{proc.stderr}")
    name = "ubm-rs.exe" if os.name == "nt" else "ubm-rs"
    binary = ROOT / "UBM" / "target" / "debug" / name
    if not binary.is_file():
        pytest.fail(f"built binary not found: {binary}")
    return binary


@pytest.fixture(scope="module")
def rust_bin() -> Path:
    return _build_binary()


@pytest.fixture(scope="module")
def rust_bin_matching_profile(rust_bin: Path) -> Path:
    payload = rust_fingerprint(rust_bin, VOCAB_V3)
    profile = unicode_profile()
    if payload["unicode_tables_sha256"] != profile["sha256"]:
        pytest.skip(
            "Python runtime Unicode profile differs from the committed Rust "
            f"tables ({profile['unicodedata_version']}/"
            f"{profile['regex_version']} vs Rust tables "
            f"{payload['unicode_version']}/{payload['regex_version']}); "
            "Rust parity integration requires a matching profile"
        )
    return rust_bin


def test_rust_fingerprint_matches_python_profile_and_vocab(rust_bin: Path):
    payload = rust_fingerprint(rust_bin, VOCAB_V3)
    profile = unicode_profile()
    if payload["unicode_tables_sha256"] != profile["sha256"]:
        pytest.skip(
            "Python runtime Unicode profile differs from the committed Rust "
            f"tables ({profile['unicodedata_version']}/{profile['regex_version']} "
            f"vs Rust tables {payload['unicode_version']}/"
            f"{payload['regex_version']}); mismatch handling is tested separately"
        )
    fp = tokenizer_fingerprint(VOCAB_V3)
    assert payload["normalization"] == fp["normalization"] == "NFC"
    assert payload["pretokenizer"] == fp["pretokenizer"]
    assert payload["vocab_sha256"] == fp["vocab_sha256"]
    assert payload["vocab_version"] == fp["vocab_version"] == 1
    assert payload["bases"] == fp["vocab_bases"] == 4096


def test_rust_encode_batch_parity(rust_bin_matching_profile: Path):
    ubm = UBM.load(VOCAB_V3)
    texts = [
        "",
        "The cat sat on the mat; 1234 numbers!  ",
        "Café naïve e\u0301lan ȩ\u0301 ọ̀ 日本語 👩\u200d🚀\t",
        "abc...   def 12٣4 \u200d\u200b\n\n",
    ]
    backend = UBMBackend(VOCAB_V3, backend="rust", binary=rust_bin_matching_profile)
    assert backend.backend == "rust"
    assert backend.describe()["binary"] == str(rust_bin_matching_profile)
    got = backend.encode_many(texts)
    for text, ids in zip(texts, got):
        assert list(map(int, ids)) == ubm.encode(text)
    assert backend.encode("The cat sat on the mat.") == ubm.encode(
        "The cat sat on the mat.")


@pytest.mark.parametrize("field", ["unicode_tables_sha256", "vocab_sha256"])
def test_rust_mismatch_fails_loudly_and_auto_falls_back(
        rust_bin: Path, monkeypatch, capsys, field):
    real = rust_fingerprint(rust_bin, VOCAB_V3)

    def fake_fingerprint(binary, vocab_file):
        payload = dict(real)
        payload[field] = "0" * 64
        return payload

    monkeypatch.setattr("UBM.backend.rust_fingerprint", fake_fingerprint)
    with pytest.raises(FingerprintMismatch, match=field):
        UBMBackend(VOCAB_V3, backend="rust", binary=rust_bin, verify_probe=False)

    backend = UBMBackend(
        VOCAB_V3, backend="auto", binary=rust_bin, verify_probe=False)
    assert backend.backend == "python"
    assert backend.requested == "auto"
    assert backend.fallback_reason and field in backend.fallback_reason
    assert "falling back to Python" in capsys.readouterr().err
    ubm = UBM.load(VOCAB_V3)
    text = "The cat sat on the mat."
    assert backend.encode(text) == ubm.encode(text)


def test_rust_probe_mismatch_fails_loudly(rust_bin_matching_profile: Path, monkeypatch):
    def wrong_encode(binary, vocab_file, texts):
        return [[999999] for _ in texts]

    monkeypatch.setattr("UBM.backend._rust_encode_frames", wrong_encode)
    with pytest.raises(FingerprintMismatch, match="BEHAVIOR MISMATCH"):
        UBMBackend(VOCAB_V3, backend="rust", binary=rust_bin_matching_profile, verify_probe=True)


def test_tokenizer_fingerprint_rejects_vocab_metadata_mismatch(tmp_path):
    payload = json.loads(VOCAB_V3.read_text(encoding="utf-8"))
    path = tmp_path / "vocab_bad.json"
    payload["normalization"] = "NFD"
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="NORMALIZATION MISMATCH"):
        tokenizer_fingerprint(path)

    payload = json.loads(VOCAB_V3.read_text(encoding="utf-8"))
    payload["pretokenizer"] = "different-pattern"
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="PRETOKENIZER MISMATCH"):
        tokenizer_fingerprint(path)


def test_token_cache_reuse_and_invalidation(tmp_path, rust_bin_matching_profile, monkeypatch):
    pytest.importorskip("numpy")
    from data.dataset import token_cache_path, tokenize_corpus_batch

    text_a = "The cat sat on the mat; 1234 numbers! Café e\u0301\n" * 6
    text_b = "Another short document with 99 words.\n"
    ubm = UBM.load(VOCAB_V3)

    first = tokenize_corpus_batch(
        [text_a, text_b], vocab_size=4096, cache_dir=str(tmp_path),
        vocab_file=str(VOCAB_V3), backend="rust")
    assert first["cache_hits"] == [False, False]
    assert first["backend_info"]["backend"] == "rust"
    assert [a.tolist() for a in first["arrays"]] == [
        ubm.encode(text_a), ubm.encode(text_b)]
    assert all(Path(p).is_file() for p in first["cache_files"])

    second = tokenize_corpus_batch(
        [text_a, text_b], vocab_size=4096, cache_dir=str(tmp_path),
        vocab_file=str(VOCAB_V3), backend="rust")
    assert second["cache_hits"] == [True, True]
    assert second["backend_info"] is None
    assert [a.tolist() for a in second["arrays"]] == [
        a.tolist() for a in first["arrays"]]
    assert second["cache_files"] == first["cache_files"]

    # A Python-backend request still reuses the identical fingerprint-keyed entry.
    python_hit = tokenize_corpus_batch(
        [text_a], vocab_size=4096, cache_dir=str(tmp_path),
        vocab_file=str(VOCAB_V3), backend="python")
    assert python_hit["cache_hits"] == [True]

    # Different source text, vocab size, vocab bytes, or Unicode fingerprint
    # must all produce different cache paths.
    base_path, _ = token_cache_path(
        text_a, vocab_size=4096, cache_dir=str(tmp_path),
        vocab_file=str(VOCAB_V3))
    other_text, _ = token_cache_path(
        text_b, vocab_size=4096, cache_dir=str(tmp_path),
        vocab_file=str(VOCAB_V3))
    other_size, _ = token_cache_path(
        text_a, vocab_size=2048, cache_dir=str(tmp_path),
        vocab_file=str(VOCAB_V3))
    assert base_path != other_text and base_path != other_size

    alt_vocab = tmp_path / "UBM" / "vocab_v3.json"
    alt_vocab.parent.mkdir()
    alt_vocab.write_bytes(VOCAB_V3.read_bytes() + b"\n")
    other_vocab, _ = token_cache_path(
        text_a, vocab_size=4096, cache_dir=str(tmp_path),
        vocab_file=str(alt_vocab))
    assert base_path != other_vocab

    import UBM.fingerprint as fp_mod
    real_profile = fp_mod.unicode_profile

    def fake_profile():
        profile = real_profile()
        profile["sha256"] = "f" * 64
        return profile

    monkeypatch.setattr(fp_mod, "unicode_profile", fake_profile)
    other_unicode, _ = token_cache_path(
        text_a, vocab_size=4096, cache_dir=str(tmp_path),
        vocab_file=str(VOCAB_V3))
    assert base_path != other_unicode


def test_warm_token_caches_and_prepare_opt_in(tmp_path, rust_bin_matching_profile, monkeypatch):
    pytest.importorskip("numpy")
    from scripts.clean_runner import warm_token_caches
    from UBM import UBM, tokenizer_fingerprint

    monkeypatch.setenv("UBM_RS_BIN", str(rust_bin_matching_profile))
    vocab = tmp_path / "UBM" / "vocab_v3.json"
    vocab.parent.mkdir(parents=True)
    vocab.write_bytes(VOCAB_V3.read_bytes())
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    texts = {
        "train": "The cat sat on the mat. " * 8,
        "val": "Café e\u0301lan 123.\n",
        "test": "Another test sentence!\n",
    }
    parts = {}
    for name, text in texts.items():
        path = data_dir / f"{name}.txt"
        path.write_text(text, encoding="utf-8")
        parts[name] = {
            "chars": len(text),
            "sha256": hashlib.sha256(text.encode()).hexdigest(),
            "books": [1],
            "file": str(path),
        }
    prepared = {
        "vocab": {"path": str(vocab), "sha256": hashlib.sha256(
            vocab.read_bytes()).hexdigest()},
        "data_dir": str(data_dir),
        "split": {"parts": parts},
    }
    ubm = UBM.load(vocab)
    fp = tokenizer_fingerprint(vocab)

    warmed = warm_token_caches(prepared, tmp_path, backend="rust")
    assert warmed["backend_used"] == "rust"
    assert warmed["backend_requested"] == "rust"
    assert warmed["fingerprint"]["sha256"] == fp["sha256"]
    for name, text in texts.items():
        entry = warmed["parts"][name]
        assert entry["tokens"] == len(ubm.encode(text))
        assert entry["cache_hit"] is False
        assert Path(entry["cache_file"]).is_file()

    again = warm_token_caches(prepared, tmp_path, backend="rust")
    assert all(v["cache_hit"] for v in again["parts"].values())
    assert again["backend_used"] == "rust"  # explicit request still validated
    assert {k: v["cache_file"] for k, v in again["parts"].items()} == {
        k: v["cache_file"] for k, v in warmed["parts"].items()}


def test_clean_kernel_emitter_bakes_backend_choice():
    from scripts.mk_clean_kernel import render_kernel

    default_src = render_kernel(tag="t", budget_s=60, seed=0)
    assert 'UBM_BACKEND = "python"' in default_src
    assert 'env["CLEAN_UBM_BACKEND"] = UBM_BACKEND' in default_src
    rust_src = render_kernel(tag="t", budget_s=60, seed=0, backend="rust")
    assert 'UBM_BACKEND = "rust"' in rust_src
    with pytest.raises(ValueError, match="backend must be"):
        render_kernel(tag="t", budget_s=60, seed=0, backend="bogus")
