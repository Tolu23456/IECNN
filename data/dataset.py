"""Packing tokenized text into fixed-length sequences (spec 06, section 1).

All splits are cached as `.npy` int32 arrays in `data/` keyed by the source
text hash, vocabulary hash, tokenizer fingerprint (normalization +
pre-tokenizer + Unicode profile) and vocabulary size, so repeated runs tokenize
once and a stale cache can never be served across vocabularies/backends.
Sequences are packed without overlap; block boundaries lose full context on a
few positions, standard practice, and the same for every model (noted in the
phase report).
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import numpy as np


def _text_hash(text: str) -> str:
    """sha256 of utf-8 bytes of the text (cache key)."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def token_cache_path(text: str, vocab_size: int = 512, cache_dir: str = "data",
                     vocab_file: str = "UBM/vocab_v0.json",
                     fingerprint: dict | None = None):
    """Return ``(npy_path, key_metadata)`` for a tokenized-text cache entry.

    The filename key includes the source content hash, vocabulary file hash and
    the complete tokenizer fingerprint (which itself covers normalization, the
    pre-tokenizer pattern, Unicode tables and the vocabulary).
    """
    from UBM.fingerprint import tokenizer_fingerprint

    fp = tokenizer_fingerprint(vocab_file) if fingerprint is None else fingerprint
    content_sha = _text_hash(text)
    key_doc = {
        "content_sha256": content_sha,
        "vocab_sha256": fp["vocab_sha256"],
        "tokenizer_fingerprint": fp["sha256"],
        "vocab_size": int(vocab_size),
    }
    canonical = json.dumps(
        key_doc, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    cache_key = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    vname = Path(vocab_file).stem
    cache = (Path(cache_dir) /
             f"tokens_{vname}_v{vocab_size}_{cache_key[:24]}.npy")
    return cache, {
        "cache_key": cache_key,
        "content_sha256": content_sha,
        "vocab_sha256": fp["vocab_sha256"],
        "tokenizer_fingerprint": fp["sha256"],
        "vocab_size": int(vocab_size),
        "vocab_file": str(vocab_file),
    }


def _save_npy_atomic(path: Path, arr: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".tmp{os.getpid()}")
    try:
        with open(tmp, "wb") as f:
            np.save(f, arr)
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink()


def tokenize_corpus_batch(texts: list[str], vocab_size: int = 512,
                          cache_dir: str = "data",
                          vocab_file: str = "UBM/vocab_v0.json",
                          backend: str | None = None) -> dict:
    """Tokenize/cache several texts, loading the backend at most once.

    Cache hits never instantiate a tokenizer. On misses, one backend process
    encodes all missing texts via the Rust framed batch protocol when selected.
    Returns arrays, cache paths and the backend/fingerprint metadata used.
    """
    from UBM.fingerprint import tokenizer_fingerprint

    fp = tokenizer_fingerprint(vocab_file)
    paths: list[Path] = []
    infos: list[dict] = []
    arrays: list[np.ndarray | None] = [None] * len(texts)
    missing: list[int] = []

    for idx, text in enumerate(texts):
        path, info = token_cache_path(
            text, vocab_size=vocab_size, cache_dir=cache_dir,
            vocab_file=vocab_file, fingerprint=fp)
        paths.append(path)
        infos.append(info)
        if path.is_file():
            arrays[idx] = np.load(path)
        else:
            missing.append(idx)

    backend_info = None
    if missing:
        from UBM.backend import UBMBackend

        backend_obj = UBMBackend(vocab_file, backend=backend)
        encoded = backend_obj.encode_many([texts[i] for i in missing])
        for idx, ids in zip(missing, encoded):
            arr = np.asarray(ids, dtype=np.int32)
            _save_npy_atomic(paths[idx], arr)
            arrays[idx] = arr
        backend_info = backend_obj.describe()

    return {
        "arrays": arrays,
        "cache_files": [str(p) for p in paths],
        "cache_hits": [i not in missing for i in range(len(texts))],
        "cache_keys": [info["cache_key"] for info in infos],
        "fingerprint": fp,
        "backend_info": backend_info,
    }


def tokenize_corpus(text: str, vocab_size: int = 512, cache_dir: str = "data",
                    vocab_file: str = "UBM/vocab_v0.json",
                    backend: str | None = None) -> np.ndarray:
    """Encode text with the given UBM vocabulary, caching ids as npy.

    `vocab_file` MUST match the vocab the model is built with (train.py passes
    config's ubm.vocab_file). The cache key includes source content hash,
    vocabulary hash, tokenizer fingerprint and vocab size so a stale stream can
    never be served across vocabularies, tokenizer behavior or backends.
    Returns an int32 array of token ids (no specials inserted).
    """
    return tokenize_corpus_batch(
        [text], vocab_size=vocab_size, cache_dir=cache_dir,
        vocab_file=vocab_file, backend=backend)["arrays"][0]


def pack_sequences(ids: np.ndarray, seq_len: int):
    """Return inputs and targets (targets shifted by one) of shape [n, seq_len].

    The token stream is chopped into disjoint windows of seq_len (a small
    remainder at the very end is dropped). inputs[i] = ids[k..k+seq_len),
    targets[i] = ids[k+1..k+seq_len+1) where the last target is the first token
    of the next window; the final piece is clamped so nothing is out of range.
    """
    n_full = (len(ids) - 1) // seq_len
    if n_full == 0:
        raise ValueError(f"need more than seq_len+1 tokens, got {len(ids)}")
    steps = np.arange(seq_len)
    starts = np.arange(n_full)[:, None] * seq_len
    idx_in = starts + steps
    idx_out = starts + steps + 1
    idx_out[:, -1] = np.minimum(idx_out[:, -1], len(ids) - 1)
    inputs = ids[idx_in]
    targets = ids[idx_out]
    return inputs.astype(np.int64), targets.astype(np.int64)


class Batcher:
    """Deterministic batch iterator over packed sequences.

    With shuffle=True the sequence order is permuted once per epoch with a
    seed-derived generator, so runs are reproducible.
    """

    def __init__(self, ids: np.ndarray, seq_len: int, batch_size: int, seed: int = 0, shuffle: bool = True):
        self.inputs, self.targets = pack_sequences(ids, seq_len)
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.rng = np.random.default_rng(seed)
        self._order = self.rng.permutation(len(self.inputs))
        self._pos = 0
        self.epoch = 0

    def next_batch(self) -> tuple[np.ndarray, np.ndarray]:
        """Return (inputs, targets) of the next batch; reshuffles at epoch end."""
        if self.shuffle and self._pos + self.batch_size > len(self.inputs):
            self._order = self.rng.permutation(len(self.inputs))
            self._pos = 0
            self.epoch += 1
        sl = slice(self._pos, self._pos + self.batch_size)
        idx = self._order[sl]
        self._pos += self.batch_size
        return self.inputs[idx], self.targets[idx]

    def __len__(self) -> int:
        """Number of full batches per epoch."""
        return len(self.inputs) // self.batch_size
