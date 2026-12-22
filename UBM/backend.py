"""Tokenizer backend selection with strict Python/Rust parity validation.

The Python implementation in ``UBM/tokenizer.py`` remains canonical.  Rust is
opt-in (``backend='rust'`` or ``UBM_BACKEND=rust``) and must prove that its
normalization, pre-tokenizer, Unicode tables and vocabulary hash match the
current Python runtime before it is allowed to produce or reuse token ids.
``backend='auto'`` uses Rust only when that validation succeeds, otherwise it
falls back loudly to Python.
"""
from __future__ import annotations

import array
import json
import os
import subprocess
import sys
from pathlib import Path

from .fingerprint import tokenizer_fingerprint
from .tokenizer import UBM

REPO_ROOT = Path(__file__).resolve().parents[1]


class BackendError(RuntimeError):
    """Base error for tokenizer backend setup/execution."""


class BackendUnavailable(BackendError):
    """The requested backend cannot be found or executed."""


class FingerprintMismatch(BackendError):
    """Rust and Python tokenizer profiles/vocabularies do not match."""


def _binary_name() -> str:
    return "ubm-rs.exe" if os.name == "nt" else "ubm-rs"


def find_rust_binary(repo_root=None) -> Path | None:
    """Locate the ubm-rs binary, honoring ``UBM_RS_BIN`` first."""
    override = os.environ.get("UBM_RS_BIN")
    if override:
        path = Path(override)
        if not path.is_file():
            raise BackendUnavailable(f"UBM_RS_BIN does not exist: {path}")
        return path
    root = Path(repo_root) if repo_root is not None else REPO_ROOT
    name = _binary_name()
    for profile in ("release", "debug"):
        candidate = root / "UBM" / "target" / profile / name
        if candidate.is_file():
            return candidate
    return None


def _run_rust(binary: Path, args: list[str], *,
              input_bytes: bytes | None = None) -> bytes:
    try:
        proc = subprocess.run(
            [str(binary), *args],
            input=input_bytes,
            capture_output=True,
        )
    except OSError as exc:
        raise BackendUnavailable(f"cannot execute ubm-rs at {binary}: {exc}") from exc
    if proc.returncode != 0:
        stderr = proc.stderr.decode("utf-8", "replace").strip()
        raise BackendError(
            f"ubm-rs {' '.join(args)} failed ({proc.returncode}): {stderr}")
    return proc.stdout


def rust_fingerprint(binary: Path, vocab_file) -> dict:
    """Read the Rust binary's embedded Unicode/tokenizer/vocabulary metadata."""
    raw = _run_rust(
        binary, ["fingerprint", "--vocab", str(vocab_file)])
    try:
        payload = json.loads(raw.decode("utf-8"))
    except Exception as exc:  # noqa: BLE001
        raise BackendError(
            f"ubm-rs fingerprint emitted invalid JSON: {exc}") from exc
    if not isinstance(payload, dict):
        raise BackendError("ubm-rs fingerprint did not emit a JSON object")
    return payload


def _rust_encode_frames(binary: Path, vocab_file, texts: list[str]) -> list[array.array]:
    if not texts:
        return []
    frames = bytearray()
    for text in texts:
        encoded = text.encode("utf-8")
        frames += len(encoded).to_bytes(8, "little", signed=False)
        frames += encoded
    raw = _run_rust(
        binary,
        ["encode-batch", "--vocab", str(vocab_file)],
        input_bytes=bytes(frames),
    )
    out: list[array.array] = []
    offset = 0
    size = len(raw)
    for _ in texts:
        if offset + 8 > size:
            raise BackendError("ubm-rs encode-batch returned a truncated frame header")
        count = int.from_bytes(raw[offset:offset + 8], "little", signed=False)
        offset += 8
        nbytes = count * 4
        if offset + nbytes > size:
            raise BackendError("ubm-rs encode-batch returned a truncated token frame")
        arr = array.array("I")
        arr.frombytes(raw[offset:offset + nbytes])
        if sys.byteorder != "little":
            arr.byteswap()
        offset += nbytes
        out.append(arr)
    if offset != size:
        raise BackendError(
            f"ubm-rs encode-batch returned {size - offset} trailing bytes")
    return out


_PARITY_PROBES = [
    "",
    "The cat sat on the mat; 1234 numbers!  ",
    ("Café naïve e\u0301lan ȩ\u0301 ọ̀ 日本語 Здравствуй! "
     "👩\u200d🚀\ta\u00a0b\u2003c\x00\x01\n\n"),
    "abc...   def 12٣4 \u200d\u200b",
]


def validate_rust_parity(binary: Path, vocab_file, *,
                         fingerprint: dict | None = None,
                         probe: bool = True) -> dict:
    """Require the Rust binary to match Python's tokenizer fingerprint.

    Returns ``{'fingerprint': python_fp, 'rust': rust_metadata}``.
    """
    expected = fingerprint if fingerprint is not None else tokenizer_fingerprint(vocab_file)
    actual = rust_fingerprint(binary, vocab_file)

    checks = [
        ("normalization", expected["normalization"], actual.get("normalization")),
        ("pretokenizer", expected["pretokenizer"], actual.get("pretokenizer")),
        ("unicode_tables_sha256", expected["unicode_tables_sha256"],
         actual.get("unicode_tables_sha256")),
        ("vocab_sha256", expected["vocab_sha256"], actual.get("vocab_sha256")),
        ("vocab_version", expected["vocab_version"], actual.get("vocab_version")),
        ("vocab_bases", expected["vocab_bases"], actual.get("bases")),
    ]
    mismatches = [
        f"{name}: python={want!r} rust={got!r}"
        for name, want, got in checks
        if got != want
    ]
    if mismatches:
        profile = expected.get("unicode_profile", {})
        raise FingerprintMismatch(
            "UBM RUST PARITY MISMATCH\n  "
            + "\n  ".join(mismatches)
            + "\nPython runtime: "
            f"python={profile.get('python_version')} "
            f"unicodedata={profile.get('unicodedata_version')} "
            f"regex={profile.get('regex_version')}"
            + "\nRust tables: "
            f"python={actual.get('python_version')} "
            f"unicodedata={actual.get('unicode_version')} "
            f"regex={actual.get('regex_version')}"
            + "\nRegenerate UBM/src/unicode_tables.rs in the target Python "
              "environment or use the Python backend."
        )

    if probe:
        ubm = UBM.load(vocab_file)
        py_ids = [ubm.encode(text) for text in _PARITY_PROBES]
        rs_ids = _rust_encode_frames(binary, vocab_file, _PARITY_PROBES)
        for idx, (want, got) in enumerate(zip(py_ids, rs_ids)):
            if list(map(int, got)) != want:
                raise FingerprintMismatch(
                    "UBM RUST BEHAVIOR MISMATCH on parity probe "
                    f"{idx}: python={want[:32]!r} rust={list(map(int, got))[:32]!r}"
                )

    return {"fingerprint": expected, "rust": actual}


class UBMBackend:
    """Uniform encode interface over the Python reference or validated Rust."""

    def __init__(self, vocab_file, *, backend: str | None = None,
                 binary=None, verify_probe: bool = True,
                 repo_root=None):
        self.vocab_file = str(vocab_file)
        self.fingerprint = tokenizer_fingerprint(self.vocab_file)
        mode = (
            backend
            or os.environ.get("UBM_BACKEND")
            or os.environ.get("CLEAN_UBM_BACKEND")
            or "python"
        ).strip().lower()
        if mode not in ("python", "rust", "auto"):
            raise ValueError(
                f"unknown UBM backend {mode!r}; expected python, rust or auto")
        self.requested = mode
        self.backend = "python"
        self.binary: Path | None = None
        self.parity: dict | None = None
        self.fallback_reason: str | None = None
        self.ubm: UBM | None = None

        if mode == "python":
            self._load_python()
            return

        try:
            bin_path = Path(binary) if binary is not None else find_rust_binary(repo_root)
            if bin_path is None:
                raise BackendUnavailable(
                    "Rust UBM requested but no ubm-rs binary was found; build it "
                    "with `cargo build --release --manifest-path UBM/Cargo.toml "
                    "--offline` or set UBM_RS_BIN")
            self.parity = validate_rust_parity(
                bin_path, self.vocab_file,
                fingerprint=self.fingerprint, probe=verify_probe)
            self.backend = "rust"
            self.binary = bin_path
        except (BackendUnavailable, FingerprintMismatch, BackendError) as exc:
            if mode != "auto":
                raise
            self.fallback_reason = str(exc)
            print(
                f"ubm-backend: Rust UBM unavailable/mismatched; falling back to "
                f"Python: {exc}",
                file=sys.stderr,
                flush=True,
            )
            self._load_python()

    def _load_python(self) -> None:
        self.ubm = UBM.load(self.vocab_file)

    def describe(self) -> dict:
        return {
            "requested": self.requested,
            "backend": self.backend,
            "binary": str(self.binary) if self.binary is not None else None,
            "fallback_reason": self.fallback_reason,
            "fingerprint": self.fingerprint,
        }

    def encode(self, text: str) -> list[int]:
        if self.backend == "python":
            assert self.ubm is not None
            return self.ubm.encode(text)
        return list(self.encode_many([text])[0])

    def encode_many(self, texts: list[str]):
        if self.backend == "python":
            assert self.ubm is not None
            return [self.ubm.encode(text) for text in texts]
        assert self.binary is not None
        return _rust_encode_frames(self.binary, self.vocab_file, list(texts))
