"""Python parity tests for the std-only Rust UBM implementation.

These are pure-Python/tokenizer tests (no torch/numpy). If cargo/rustc are not
installed the tests skip; otherwise they build the dependency-free crate and
compare it against the Python reference in UBM/tokenizer.py.
"""
from __future__ import annotations

import json
import os
import random
import shutil
import subprocess
import unicodedata
from pathlib import Path

import pytest
import regex

from UBM import UBM, chunk_text, normalize_text

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "UBM" / "Cargo.toml"
TABLE_UNICODE_VERSION = "17.0.0"


def _build_binary() -> Path:
    override = os.environ.get("UBM_RS_BIN")
    if override:
        path = Path(override)
        if not path.is_file():
            pytest.fail(f"UBM_RS_BIN does not exist: {path}")
        return path
    cargo = shutil.which("cargo")
    if not cargo or not shutil.which("rustc"):
        pytest.skip("cargo/rustc unavailable; skipping Rust UBM parity tests")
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


def _run_bytes(binary: Path, *args: str, stdin: str | bytes | None = None) -> bytes:
    data = stdin.encode("utf-8") if isinstance(stdin, str) else stdin
    proc = subprocess.run(
        [str(binary), *args],
        input=data,
        capture_output=True,
    )
    assert proc.returncode == 0, (
        f"ubm-rs {' '.join(args)} failed ({proc.returncode}): "
        f"{proc.stderr.decode('utf-8', 'replace')}"
    )
    return proc.stdout


def _run_text(binary: Path, *args: str, stdin: str | bytes | None = None) -> str:
    return _run_bytes(binary, *args, stdin=stdin).decode("utf-8")


def _run_encode(binary: Path, vocab: Path, text: str) -> list[int]:
    out = _run_text(binary, "encode", "--vocab", str(vocab), stdin=text)
    return [int(token) for token in out.split()]


def _run_decode(binary: Path, vocab: Path, ids: list[int]) -> str:
    return _run_text(
        binary,
        "decode",
        "--vocab",
        str(vocab),
        stdin=" ".join(str(i) for i in ids),
    )


def _random_pool() -> list[str]:
    # Mix letters, numbers, punctuation, whitespace, combining marks,
    # unassigned-in-unicodedata code points and emoji. The two probe code
    # points are included only when the installed regex agrees with the
    # generated tables; Unicode versions classify them differently.
    pool = (
        list(" abcXYZ\t\r\n.,!'123")
        + [
            "\u00a0", "\u2003", "\u200d", "\x1c", "\x1f", "\u0301",
            "\u0300", "\u0323", "é", "ọ", "٣", "①", "Ⅷ", "\u200b",
            "\u2028", "\ufeff", "中", "あ", "😀", "\u1100", "\u1161",
            "\u11a8",
        ]
    )
    for probe in ("\u0378", "\u0558"):
        if regex.fullmatch(r"\p{L}", probe):
            pool.append(probe)
    return pool


def test_rust_normalization_matches_python(rust_bin: Path):
    edge_cases = [
        "", "abc", "e\u0301", "e\u0301\u0327", "ȩ\u0301", "ọ̀", "ẹ́",
        "Ångström", "\u1100\u1161\u11a8", "\uac01", "\u2126",
        "A\u030a\u0301", "x\u0301y", "👩\u200d🚀", "日本語",
        "a\u00a0b", "a\u200db", "\x00\x01\x1a\x7f",
    ]
    for text in edge_cases:
        expected = normalize_text(text).encode("utf-8")
        got = _run_bytes(rust_bin, "normalize", stdin=text)
        assert got == expected, f"NFC mismatch for {text!r}"

    rng = random.Random(12345)
    pool = [
        0x41, 0x45, 0x53, 0x4F, 0x55, 0x61, 0x65, 0x73, 0x6F, 0x75,
        0x3B1, 0x3C9, 0x0410, 0x0430, 0x1100, 0x1161, 0x11A8,
        0x0300, 0x0301, 0x0302, 0x0303, 0x0304, 0x0307, 0x0308,
        0x030A, 0x0323, 0x0327, 0x031B, 0x05B0, 0x05B4, 0x0E31,
        0x0E48, 0x3099, 0x309A, 0x2126, 0x212B, 0x1E69, 0x01E9,
        0x0229, 0xAC00, 0xAC01,
    ]
    for _ in range(150):
        text = "".join(chr(rng.choice(pool)) for _ in range(rng.randint(0, 20)))
        expected = normalize_text(text).encode("utf-8")
        got = _run_bytes(rust_bin, "normalize", stdin=text)
        assert got == expected, f"NFC mismatch for {text!r} ({[hex(ord(c)) for c in text]})"


def test_rust_normalization_matches_python_for_every_scalar(rust_bin: Path):
    if unicodedata.unidata_version != TABLE_UNICODE_VERSION:
        pytest.skip(
            "Rust Unicode tables were generated with Unicode "
            f"{TABLE_UNICODE_VERSION}; this Python uses "
            f"{unicodedata.unidata_version}"
        )
    # A newline starter separates every scalar value, so one call covers the
    # whole Unicode scalar domain without boundary interactions.
    text = "\n".join(
        chr(cp) for cp in range(0x110000) if not (0xD800 <= cp <= 0xDFFF)
    )
    expected = normalize_text(text).encode("utf-8")
    got = _run_bytes(rust_bin, "normalize", stdin=text.encode("utf-8"))
    assert got == expected


def test_rust_pretokenizer_matches_python(rust_bin: Path):
    cases = [
        "", " ", "  ", "   ", " abc", "  abc", "abc  ", "abc   ",
        "a  b", "a \t b", "a\tb", "\n\n", "a\n\nb", "don't", "1234",
        "12 3456", "12\t3456", "ọ̀", "é", "e\u0301\u0327", "x\u0301y",
        "👩\u200d🚀", "日本語", "a\u00a0b", "a\u2003b", " \u00a0a",
        "a\u200db", "12٣4", "١٢٣٤", "abc...   def", "\t \n", "\r\n",
        "a\x1cb", "a\x1fb", "\u0301a\u0301",
    ]
    for probe in ("\u0558", "\u0378"):
        if regex.fullmatch(r"\p{L}", probe):
            cases.append(probe)
    for text in cases:
        expected = chunk_text(normalize_text(text))
        got = json.loads(_run_text(rust_bin, "chunks", stdin=text))
        assert got == expected, f"chunk mismatch for {text!r}"

    rng = random.Random(2026)
    pool = _random_pool()
    for _ in range(120):
        text = "".join(rng.choice(pool) for _ in range(rng.randint(0, 40)))
        expected = chunk_text(normalize_text(text))
        got = json.loads(_run_text(rust_bin, "chunks", stdin=text))
        assert got == expected, f"chunk mismatch for {text!r}"


@pytest.mark.parametrize("vocab_version", [1, 2, 3, 4])
def test_rust_encode_decode_matches_python(rust_bin: Path, vocab_version: int):
    vocab = ROOT / "UBM" / f"vocab_v{vocab_version}.json"
    ubm = UBM.load(vocab)
    sample = (
        "The cat sat on the mat; 1234 numbers!  "
        "\"Don't go,\" she said — it's 12:45.\n\n"
        "Café naïve E\u0301lan ȩ\u0301 ọ̀ 日本語 Здравствуй! 👩\u200d🚀\t"
        "a\u00a0b\u2003c\x00\x01\x1a\x7f "
        "The cat sat on the mat; 1234 numbers!  "
    ) * 2
    expected_ids = ubm.encode(sample)
    got_ids = _run_encode(rust_bin, vocab, sample)
    assert got_ids == expected_ids
    expected_text = ubm.decode(expected_ids)
    got_text = _run_decode(rust_bin, vocab, got_ids)
    assert got_text == expected_text
    assert got_text == normalize_text(sample)


def test_rust_encode_random_unicode_parity(rust_bin: Path):
    vocab = ROOT / "UBM" / "vocab_v3.json"
    ubm = UBM.load(vocab)
    rng = random.Random(99)
    pool = _random_pool()
    for _ in range(8):
        text = "".join(rng.choice(pool) for _ in range(rng.randint(0, 80)))
        expected = ubm.encode(text)
        got = _run_encode(rust_bin, vocab, text)
        assert got == expected, f"encode mismatch for {text!r}"


def test_rust_decode_invalid_utf8_matches_python(rust_bin: Path):
    vocab = ROOT / "UBM" / "vocab_v3.json"
    ubm = UBM.load(vocab)
    id_cases = [
        [128],
        [192, 175],
        [224, 128, 175],
        [237, 160, 128],
        [240, 128, 128, 175],
        [226, 130],
        [226, 40, 161],
        [80, 0, 192, 175, 1],
    ]
    for ids in id_cases:
        expected = ubm.decode(ids)
        got = _run_decode(rust_bin, vocab, ids)
        assert got == expected, f"decode mismatch for {ids}"


def test_rust_cli_info_and_error_handling(rust_bin: Path):
    vocab = ROOT / "UBM" / "vocab_v3.json"
    ubm = UBM.load(vocab)
    info = _run_text(rust_bin, "info", "--vocab", str(vocab))
    assert f"bases: {len(ubm.bases)}" in info
    assert f"active: {sum(b.active for b in ubm.bases)}" in info

    bad = subprocess.run(
        [str(rust_bin), "decode", "--vocab", str(vocab), "--ids", "999999"],
        capture_output=True,
        text=True,
    )
    assert bad.returncode != 0
    assert "out of range" in bad.stderr
