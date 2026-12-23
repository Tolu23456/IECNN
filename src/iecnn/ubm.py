"""Universal BaseMapping (UBM) — lossless base tokenizer.

Implements the v0 specification in docs/ubm.md using only the Python standard
library. Every base has a recorded expansion; parsing is total over raw bytes.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Iterable, Sequence

SPECIAL_NAMES = ("<pad>", "<bos>", "<end>")
PAD_ID, BOS_ID, END_ID = 0, 1, 2
BYTE_OFFSET = 3
BYTE_COUNT = 256
ATOM_OFFSET = BYTE_OFFSET + BYTE_COUNT  # 259


def _is_surrogateescape(ch: str) -> bool:
    return 0xDC80 <= ord(ch) <= 0xDCFF


def _bytes_to_symbols(data: bytes) -> list[str]:
    """Losslessly scan bytes into valid Unicode characters (surrogates kept for invalid bytes)."""
    return list(data.decode("utf-8", errors="surrogateescape"))


@dataclass(frozen=True)
class BaseRecord:
    """One compound base in the hierarchy."""

    children: tuple[int, ...]


@dataclass
class UBM:
    """A trained Universal BaseMapping tokenizer."""

    atoms: list[str] = field(default_factory=list)
    compounds: list[BaseRecord] = field(default_factory=list)
    config: dict[str, Any] = field(default_factory=dict)
    training_fingerprint: str = ""

    def __post_init__(self) -> None:
        self.atoms = list(self.atoms)
        seen_atoms: set[str] = set()
        for ch in self.atoms:
            if not isinstance(ch, str) or len(ch) != 1:
                raise ValueError("each atom must be one Unicode character")
            if _is_surrogateescape(ch):
                raise ValueError("surrogate-escaped bytes cannot be character atoms")
            if ch in seen_atoms:
                raise ValueError(f"duplicate character atom {ch!r}")
            seen_atoms.add(ch)
        self.compounds = [BaseRecord(tuple(c)) if not isinstance(c, BaseRecord) else c for c in self.compounds]
        self._rebuild()

    # ------------------------------------------------------------------ tables
    @property
    def atom_offset(self) -> int:
        return ATOM_OFFSET

    @property
    def compound_offset(self) -> int:
        return ATOM_OFFSET + len(self.atoms)

    @property
    def vocab_size(self) -> int:
        return self.compound_offset + len(self.compounds)

    def _rebuild(self) -> None:
        self.atom_to_id: dict[str, int] = {
            ch: ATOM_OFFSET + i for i, ch in enumerate(self.atoms)
        }
        self.id_to_atom: dict[int, str] = {
            ATOM_OFFSET + i: ch for i, ch in enumerate(self.atoms)
        }
        self.expansions: dict[int, tuple[int, ...]] = {}
        self.flat_atoms: dict[int, tuple[int, ...]] = {}
        self.spelling_bytes: dict[int, bytes] = {}
        self.byte_lengths: dict[int, int] = {PAD_ID: 0, BOS_ID: 0, END_ID: 0}

        # byte fallback bases
        for b in range(BYTE_COUNT):
            bid = BYTE_OFFSET + b
            self.expansions[bid] = (bid,)
            self.flat_atoms[bid] = (bid,)
            self.spelling_bytes[bid] = bytes([b])
            self.byte_lengths[bid] = 1
        # character atoms
        for ch, aid in self.atom_to_id.items():
            raw = ch.encode("utf-8")
            self.expansions[aid] = (aid,)
            self.flat_atoms[aid] = (aid,)
            self.spelling_bytes[aid] = raw
            self.byte_lengths[aid] = len(raw)
        # compound bases in creation order
        flat_seen: set[tuple[int, ...]] = set(self.flat_atoms.values())
        for idx, rec in enumerate(self.compounds):
            cid = self.compound_offset + idx
            if not rec.children:
                raise ValueError(f"compound base {cid} has no children")
            for child in rec.children:
                if child < 0 or child >= cid or child not in self.spelling_bytes:
                    raise ValueError(f"compound base {cid} has invalid child {child}")
            flat: list[int] = []
            raw_parts: list[bytes] = []
            for child in rec.children:
                flat.extend(self.flat_atoms[child])
                raw_parts.append(self.spelling_bytes[child])
            flat_t = tuple(flat)
            if flat_t in flat_seen:
                raise ValueError(f"duplicate flattened expansion for base {cid}")
            flat_seen.add(flat_t)
            self.expansions[cid] = tuple(rec.children)
            self.flat_atoms[cid] = flat_t
            self.spelling_bytes[cid] = b"".join(raw_parts)
            self.byte_lengths[cid] = sum(self.byte_lengths[c] for c in rec.children)
        self._flat_spellings: set[tuple[int, ...]] = set(self.flat_atoms.values())
        self._build_matcher()

    def _build_matcher(self) -> None:
        """Build a trie over flattened atomic IDs for base matching."""
        trie: dict[int, Any] = {}
        ids = [BYTE_OFFSET + b for b in range(BYTE_COUNT)]
        ids.extend(self.atom_to_id.values())
        ids.extend(range(self.compound_offset, self.vocab_size))
        for bid in ids:
            node = trie
            for atom in self.flat_atoms[bid]:
                node = node.setdefault(atom, {})
            # A flat atomic spelling is unique across bases (validated).
            node[0] = bid
        self._trie = trie

    # ------------------------------------------------------------------ scanning
    def scan_atoms(self, data: bytes) -> list[int]:
        """Scan raw bytes into atomic base IDs (observed chars, else byte fallback)."""
        out: list[int] = []
        for ch in data.decode("utf-8", errors="surrogateescape"):
            o = ord(ch)
            if 0xDC80 <= o <= 0xDCFF:
                out.append(BYTE_OFFSET + (o - 0xDC00))
            else:
                aid = self.atom_to_id.get(ch)
                if aid is not None:
                    out.append(aid)
                else:
                    for b in ch.encode("utf-8"):
                        out.append(BYTE_OFFSET + b)
        return out

    # ------------------------------------------------------------------ parsing
    def _matches_at(self, seq: Sequence[int], start: int) -> list[tuple[int, int]]:
        node = self._trie
        out: list[tuple[int, int]] = []
        end = start
        n = len(seq)
        while end < n:
            nxt = node.get(seq[end])
            if nxt is None:
                break
            node = nxt
            kind = node.get(0)
            if kind is not None:
                out.append((end + 1, kind))
            end += 1
        return out

    def parse_atoms(self, seq: Sequence[int]) -> list[int]:
        """Canonical parse: fewest bases, then longest-left, then lowest ID."""
        n = len(seq)
        if n == 0:
            return []
        matches: list[list[tuple[int, int]]] = [self._matches_at(seq, i) for i in range(n)]
        inf = n + 1
        dp = [inf] * (n + 1)
        choice: list[tuple[int, int] | None] = [None] * n
        dp[n] = 0
        # dp[i] = min 1 + dp[end]; among optimal choose longest, then lowest ID.
        for i in range(n - 1, -1, -1):
            best: tuple[int, int, int] | None = None  # (count, -length, id)
            for end, bid in matches[i]:
                if dp[end] >= inf:
                    continue
                cand = (1 + dp[end], -(end - i), bid)
                if best is None or cand < best:
                    best = cand
                    choice[i] = (end, bid)
            if best is None:
                raise ValueError(f"no base match at atomic position {i}")
            dp[i] = best[0]
        out: list[int] = []
        i = 0
        while i < n:
            nxt = choice[i]
            assert nxt is not None
            end, bid = nxt
            out.append(bid)
            i = end
        return out

    def encode(self, data: bytes) -> list[int]:
        """Encode raw bytes to base IDs."""
        return self.parse_atoms(self.scan_atoms(data))

    def encode_text(self, text: str) -> list[int]:
        return self.encode(text.encode("utf-8"))

    def decode(self, ids: Iterable[int]) -> bytes:
        """Decode base IDs back to the exact original bytes."""
        parts: list[bytes] = []
        for bid in ids:
            bid = int(bid)
            if 0 <= bid < len(SPECIAL_NAMES):
                continue
            if bid not in self.spelling_bytes:
                raise ValueError(f"unknown base id {bid}")
            parts.append(self.spelling_bytes[bid])
        return b"".join(parts)

    def decode_text(self, ids: Iterable[int]) -> str:
        return self.decode(ids).decode("utf-8", errors="surrogateescape")

    def token_byte_length(self, bid: int) -> int:
        return self.byte_lengths.get(int(bid), 0)

    # ------------------------------------------------------------------ learning
    def _mine_frequent(self, seq: Sequence[int], max_len: int, min_occ: int) -> list[tuple[tuple[int, ...], int]]:
        """Prefix-support mining of contiguous base sequences of length 2..max_len."""
        n = len(seq)
        found: list[tuple[tuple[int, ...], int]] = []
        if max_len < 2 or n < 2:
            return found
        prev: dict[tuple[int, ...], int] = {}
        # length 2: count all overlapping pairs
        pair_counts: Counter[tuple[int, ...]] = Counter(zip(seq, seq[1:])) if n >= 2 else Counter()
        cur = {ng: c for ng, c in pair_counts.items() if c >= min_occ}
        for ng, c in cur.items():
            found.append((ng, c))
        prev = cur
        for length in range(3, max_len + 1):
            if not prev or n < length:
                break
            cur_counts: Counter[tuple[int, ...]] = Counter()
            # Only extend sequences whose (length-1)-prefix is frequent.
            for i in range(0, n - length + 1):
                prefix = tuple(seq[i : i + length - 1])
                if prefix in prev:
                    cur_counts[prefix + (seq[i + length - 1],)] += 1
            cur = {ng: c for ng, c in cur_counts.items() if c >= min_occ}
            for ng, c in cur.items():
                found.append((ng, c))
            prev = cur
        return found

    def _has_flat(self, flat: tuple[int, ...]) -> bool:
        return flat in self._flat_spellings

    def learn_bases(
        self,
        data: bytes,
        *,
        max_compounds: int = 512,
        max_len: int = 6,
        min_occ: int = 2,
        mu: float = 2.0,
        min_gain: float = 0.0,
        verbose: bool = False,
    ) -> "UBM":
        """Induce compound bases from training bytes only (greedy gain rule)."""
        if int(max_compounds) < 0:
            raise ValueError("max_compounds must be >= 0")
        if int(max_len) < 2:
            raise ValueError("max_len must be >= 2")
        if int(min_occ) < 1:
            raise ValueError("min_occ must be >= 1")
        if float(mu) < 0.0 or not math.isfinite(float(mu)):
            raise ValueError("mu must be finite and >= 0")
        if not math.isfinite(float(min_gain)):
            raise ValueError("min_gain must be finite")
        self.config = {
            "max_compounds": int(max_compounds),
            "max_len": int(max_len),
            "min_occ": int(min_occ),
            "mu": float(mu),
            "min_gain": float(min_gain),
        }
        self.training_fingerprint = hashlib.sha256(data).hexdigest()
        # The atomic scan is invariant while compounds are added; parse it
        # against the updated base tree on each greedy iteration.
        atom_seq = self.scan_atoms(data)
        added = 0
        while added < max_compounds:
            parsed = self.parse_atoms(atom_seq)
            frequent = self._mine_frequent(parsed, max_len, min_occ)
            if not frequent:
                break
            best: tuple[float, int, tuple[int, ...], int] | None = None
            for cand, occ in frequent:
                flat: list[int] = []
                for bid in cand:
                    flat.extend(self.flat_atoms[bid])
                if self._has_flat(tuple(flat)):
                    continue
                gain = (len(cand) - 1) * occ - mu * len(cand)
                if gain <= min_gain:
                    continue
                # max gain, then longer, then lexicographically smaller candidate
                if best is None or (gain, len(cand)) > (best[0], best[1]) or (
                    (gain, len(cand)) == (best[0], best[1]) and cand < best[2]
                ):
                    best = (gain, len(cand), cand, occ)
            if best is None:
                break
            _gain, _length, cand, occ = best
            self.compounds.append(BaseRecord(tuple(cand)))
            self._rebuild()
            added += 1
            if verbose:
                print(f"[ubm] +base {self.vocab_size - 1} <- {cand} occ={occ} gain={_gain:.2f}")
        return self

    @classmethod
    def train(
        cls,
        data: bytes,
        *,
        max_compounds: int = 512,
        max_len: int = 6,
        min_occ: int = 2,
        mu: float = 2.0,
        min_gain: float = 0.0,
        verbose: bool = False,
    ) -> "UBM":
        chars: set[str] = set()
        for ch in data.decode("utf-8", errors="surrogateescape"):
            if not _is_surrogateescape(ch):
                chars.add(ch)
        tokenizer = cls(atoms=sorted(chars, key=ord))
        return tokenizer.learn_bases(
            data,
            max_compounds=max_compounds,
            max_len=max_len,
            min_occ=min_occ,
            mu=mu,
            min_gain=min_gain,
            verbose=verbose,
        )

    # ------------------------------------------------------------------ serialization
    def to_dict(self) -> dict[str, Any]:
        compounds = []
        for idx, rec in enumerate(self.compounds):
            cid = self.compound_offset + idx
            compounds.append(
                {
                    "children": list(rec.children),
                    "flat_atom_ids": list(self.flat_atoms[cid]),
                }
            )
        return {
            "format": "iecnn-ubm",
            "version": 0,
            "specials": list(SPECIAL_NAMES),
            "atoms": list(self.atoms),
            "compounds": compounds,
            "config": dict(self.config),
            "training_fingerprint": self.training_fingerprint,
        }

    @classmethod
    def from_dict(cls, obj: dict[str, Any]) -> "UBM":
        if obj.get("format") != "iecnn-ubm":
            raise ValueError("not a UBM artifact")
        if list(obj.get("specials", [])) != list(SPECIAL_NAMES):
            raise ValueError("unsupported special-token layout")
        compounds: list[BaseRecord] = []
        declared_flats: list[tuple[int, ...] | None] = []
        for entry in obj.get("compounds", []):
            if isinstance(entry, dict):
                if "children" not in entry:
                    raise ValueError("compound record missing children")
                children = tuple(int(x) for x in entry["children"])
                declared = entry.get("flat_atom_ids")
                flat = None if declared is None else tuple(int(x) for x in declared)
            else:
                # Backward-compatible with early list-only artifacts.
                children = tuple(int(x) for x in entry)
                flat = None
            compounds.append(BaseRecord(children))
            declared_flats.append(flat)
        tok = cls(
            atoms=list(obj.get("atoms", [])),
            compounds=compounds,
            config=dict(obj.get("config", {})),
            training_fingerprint=str(obj.get("training_fingerprint", "")),
        )
        for idx, declared in enumerate(declared_flats):
            if declared is not None:
                cid = tok.compound_offset + idx
                if declared != tok.flat_atoms[cid]:
                    raise ValueError(f"declared flat spelling mismatch for base {cid}")
        return tok

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "UBM":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))
