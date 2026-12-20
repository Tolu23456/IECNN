"""Unicode-table profile shared by table generation and tokenizer fingerprints.

The Rust tokenizer stores generated copies of the Unicode data used by the
Python reference: ``\\p{L}`` / ``\\p{N}`` / ``\\s`` from ``regex`` and NFC
combining classes / decompositions / compositions from ``unicodedata``.  This
module computes the same canonical tables from the *current Python runtime* and
hashes them, so a cache or Rust call can prove that both runtimes agree instead
of silently producing different token ids on a different Unicode version.
"""
from __future__ import annotations

import hashlib
import platform
import sys
import unicodedata
from functools import lru_cache

import regex

HANGUL_SBASE = 0xAC00
HANGUL_SEND = 0xD7A3

# One sentinel stands in for the surrogate block U+D800..U+DFFF so regex never
# joins matches across the non-scalar gap. It matches none of L/N/WS.
_SURROGATE_CP = 0xD800
_SURROGATE_SENTINEL = "\x00"


def _is_scalar(cp: int) -> bool:
    return not (0xD800 <= cp <= 0xDFFF)


@lru_cache(maxsize=1)
def _scalar_text() -> str:
    return (
        "".join(chr(cp) for cp in range(_SURROGATE_CP))
        + _SURROGATE_SENTINEL
        + "".join(chr(cp) for cp in range(0xE000, 0x110000))
    )


def _index_to_cp(index: int) -> int:
    if index < _SURROGATE_CP:
        return index
    if index == _SURROGATE_CP:
        raise AssertionError("sentinel matched a Unicode property pattern")
    # The 2048 surrogates were replaced by one sentinel character.
    return index + 0x7FF


def _property_ranges(pattern: str) -> list[tuple[int, int]]:
    """Return maximal [start, end] scalar ranges matching ``pattern``."""
    text = _scalar_text()
    return [
        (_index_to_cp(m.start()), _index_to_cp(m.end() - 1))
        for m in regex.finditer(pattern, text)
    ]


@lru_cache(maxsize=1)
def build_tables():
    """Build canonical Unicode tables from the installed Python runtime.

    Returns ``(letter, number, whitespace, ccc, decomp, compose)`` where
    ranges are inclusive ``(start, end)`` tuples and ``compose`` is sorted.
    """
    letter_ranges = _property_ranges(r"\p{L}+")
    number_ranges = _property_ranges(r"\p{N}+")
    ws_ranges = _property_ranges(r"\s+")

    ccc_ranges: list[tuple[int, int, int]] = []
    start = prev = -1
    current = 0
    for cp in range(0x110000):
        value = unicodedata.combining(chr(cp)) if _is_scalar(cp) else 0
        if value:
            if start >= 0 and value == current and cp == prev + 1:
                prev = cp
            else:
                if start >= 0:
                    ccc_ranges.append((start, prev, current))
                start = prev = cp
                current = value
        elif start >= 0:
            ccc_ranges.append((start, prev, current))
            start = prev = -1
            current = 0
    if start >= 0:
        ccc_ranges.append((start, prev, current))

    # Direct canonical decompositions (excluding algorithmic Hangul). Each
    # entry is (cp, first, second); second == 0 is a singleton mapping.
    decomp: list[tuple[int, int, int]] = []
    for cp in range(0x110000):
        if not _is_scalar(cp) or HANGUL_SBASE <= cp <= HANGUL_SEND:
            continue
        raw = unicodedata.decomposition(chr(cp))
        if not raw or raw.startswith("<"):
            continue
        seq = tuple(int(x, 16) for x in raw.split())
        if len(seq) not in (1, 2):
            raise RuntimeError(
                f"unexpected canonical decomposition length for U+{cp:04X}: {seq}")
        first = seq[0]
        second = seq[1] if len(seq) == 2 else 0
        if first == 0 or (len(seq) == 2 and second == 0):
            raise RuntimeError("NUL used as decomposition sentinel")
        decomp.append((cp, first, second))

    # NFC composition pairs: direct two-character canonical decompositions
    # that actually compose back under Python's NFC implementation.
    compose: list[tuple[int, int, int]] = []
    for cp, a, b in decomp:
        if b == 0:
            continue
        if unicodedata.normalize("NFC", chr(a) + chr(b)) == chr(cp):
            compose.append((a, b, cp))
    compose.sort()

    return (
        tuple(letter_ranges),
        tuple(number_ranges),
        tuple(ws_ranges),
        tuple(ccc_ranges),
        tuple(decomp),
        tuple(compose),
    )


def tables_sha256(tables) -> str:
    """Canonical SHA-256 over the generated tables.

    The generator embeds this digest in ``UBM/src/unicode_tables.rs``.  Python
    computes it from its live ``regex``/``unicodedata`` tables, so equality is
    a direct behavior/profile check across runtimes.
    """
    letter, number, whitespace, ccc, decomp, compose = tables
    h = hashlib.sha256()
    h.update(b"ubm-unicode-tables-v1\n")

    def emit_ranges2(tag: str, rows) -> None:
        h.update(f"{tag} {len(rows)}\n".encode("ascii"))
        for a, b in rows:
            h.update(f"{a:06X} {b:06X}\n".encode("ascii"))

    def emit_ranges3(tag: str, rows) -> None:
        h.update(f"{tag} {len(rows)}\n".encode("ascii"))
        for a, b, v in rows:
            h.update(f"{a:06X} {b:06X} {v:02X}\n".encode("ascii"))

    emit_ranges2("L", letter)
    emit_ranges2("N", number)
    emit_ranges2("WS", whitespace)
    emit_ranges3("CCC", ccc)
    h.update(f"DECOMP {len(decomp)}\n".encode("ascii"))
    for cp, a, b in decomp:
        h.update(f"{cp:06X} {a:06X} {b:06X}\n".encode("ascii"))
    h.update(f"COMPOSE {len(compose)}\n".encode("ascii"))
    for a, b, cp in compose:
        h.update(f"{a:06X} {b:06X} {cp:06X}\n".encode("ascii"))
    return h.hexdigest()


@lru_cache(maxsize=1)
def _unicode_profile_cached() -> dict:
    tables = build_tables()
    return {
        "schema": 1,
        "sha256": tables_sha256(tables),
        "python_version": platform.python_version(),
        "python_implementation": platform.python_implementation(),
        "unicodedata_version": unicodedata.unidata_version,
        "regex_version": regex.__version__,
        "counts": {
            "letter_ranges": len(tables[0]),
            "number_ranges": len(tables[1]),
            "whitespace_ranges": len(tables[2]),
            "ccc_ranges": len(tables[3]),
            "decompositions": len(tables[4]),
            "compositions": len(tables[5]),
        },
    }


def unicode_profile() -> dict:
    """Return the current Python runtime's Unicode profile (cached)."""
    prof = _unicode_profile_cached()
    return {**prof, "counts": dict(prof["counts"])}


if __name__ == "__main__":
    import json

    print(json.dumps(unicode_profile(), indent=1, sort_keys=True))
    print("python", sys.version.split()[0], file=sys.stderr)
