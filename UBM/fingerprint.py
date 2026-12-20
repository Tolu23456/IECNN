"""Tokenizer identity/fingerprint for UBM vocabularies.

A cached token stream is only valid for the exact combination of:

* normalization (NFC),
* pre-tokenizer pattern,
* the Unicode tables actually used by the Python runtime, and
* the vocabulary file (byte hash + version/size).

``tokenizer_fingerprint`` returns that identity plus a single SHA-256 digest
suitable for cache keys and manifests.  The Rust tokenizer exposes the same
Unicode digest, normalization, pattern and vocabulary hash so a mismatch fails
loudly before Rust-produced ids can be reused or cached.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from .tokenizer import NORMALIZATION, PRETOKENIZER_PATTERN
from .unicode_profile import unicode_profile

FINGERPRINT_SCHEMA = 1


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def tokenizer_fingerprint(vocab_file) -> dict:
    """Return the canonical tokenizer fingerprint for ``vocab_file``.

    Raises ValueError if the vocabulary's recorded normalization or
    pre-tokenizer pattern disagrees with the reference implementation.
    """
    path = Path(vocab_file)
    raw = path.read_bytes()
    vocab_sha256 = hashlib.sha256(raw).hexdigest()
    try:
        payload = json.loads(raw.decode("utf-8"))
    except Exception as exc:  # noqa: BLE001 - report the file clearly
        raise ValueError(f"cannot read UBM vocabulary {path}: {exc}") from exc
    if not isinstance(payload, dict):
        raise ValueError(f"UBM vocabulary {path} must be a JSON object")

    recorded_norm = payload.get("normalization")
    if recorded_norm is not None and recorded_norm != NORMALIZATION:
        raise ValueError(
            f"UBM NORMALIZATION MISMATCH in {path}: file records "
            f"{recorded_norm!r}, reference uses {NORMALIZATION!r}")
    recorded_pretok = payload.get("pretokenizer")
    if recorded_pretok is not None and recorded_pretok != PRETOKENIZER_PATTERN:
        raise ValueError(
            f"UBM PRETOKENIZER MISMATCH in {path}: file records "
            f"{recorded_pretok!r}, reference uses {PRETOKENIZER_PATTERN!r}")

    bases = payload.get("bases")
    if not isinstance(bases, list):
        raise ValueError(f"UBM vocabulary {path} is missing a bases array")

    profile = unicode_profile()
    identity = {
        "schema": FINGERPRINT_SCHEMA,
        "normalization": NORMALIZATION,
        "pretokenizer": PRETOKENIZER_PATTERN,
        "unicode_tables_sha256": profile["sha256"],
        "vocab_sha256": vocab_sha256,
        "vocab_version": payload.get("vocab_version"),
        "vocab_bases": len(bases),
    }
    canonical = json.dumps(
        identity, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    return {
        **identity,
        "sha256": digest,
        "vocab_file": str(path),
        "unicode_profile": profile,
    }


def tokenizer_identity_canonical(fp: dict) -> str:
    """Canonical JSON of only the fields contributing to ``fp['sha256']``."""
    identity = {
        "schema": fp["schema"],
        "normalization": fp["normalization"],
        "pretokenizer": fp["pretokenizer"],
        "unicode_tables_sha256": fp["unicode_tables_sha256"],
        "vocab_sha256": fp["vocab_sha256"],
        "vocab_version": fp["vocab_version"],
        "vocab_bases": fp["vocab_bases"],
    }
    return json.dumps(
        identity, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
