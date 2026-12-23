#!/usr/bin/env python3
"""Split enwik8 into 90/5/5 MB byte splits and train UBM on the training split.

The UBM fingerprint and split hashes are written to ``manifest.json`` for run
reproducibility. UBM induction only ever reads ``train.bin``.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
import urllib.request
import zipfile

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from iecnn.ubm import UBM  # noqa: E402

ENWIK8_URL = "https://mattmahoney.net/dc/enwik8.zip"
DEFAULT_SIZES = (90_000_000, 5_000_000, 5_000_000)


def split_bytes(data: bytes, sizes: tuple[int, int, int] = DEFAULT_SIZES) -> tuple[bytes, bytes, bytes]:
    total = sum(sizes)
    if len(data) < total:
        raise ValueError(f"input has {len(data)} bytes; need at least {total}")
    a, b, c = sizes
    return data[:a], data[a : a + b], data[a + b : a + b + c]


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _obtain_input(args: argparse.Namespace, out_dir: Path) -> bytes:
    if args.input:
        return Path(args.input).read_bytes()
    if not args.download:
        raise SystemExit("pass --input enwik8 or --download")
    zip_path = out_dir / "enwik8.zip"
    if not zip_path.exists():
        print(f"downloading {ENWIK8_URL} -> {zip_path}")
        urllib.request.urlretrieve(ENWIK8_URL, zip_path)
    with zipfile.ZipFile(zip_path) as zf:
        names = [n for n in zf.namelist() if n.endswith("enwik8") or n == "enwik8"]
        if not names:
            raise SystemExit(f"no enwik8 member inside {zip_path}")
        return zf.read(names[0])


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", help="path to raw 100 MB enwik8 file")
    p.add_argument("--download", action="store_true", help="download enwik8.zip if --input omitted")
    p.add_argument("--out-dir", default="data/enwik8")
    p.add_argument("--max-compounds", type=int, default=512)
    p.add_argument("--max-len", type=int, default=6)
    p.add_argument("--min-occ", type=int, default=2)
    p.add_argument("--mu", type=float, default=2.0)
    p.add_argument("--ubm-train-bytes", type=int, default=None,
                   help="optional cap for smoke UBM induction (still from train split only)")
    p.add_argument("--skip-ubm", action="store_true")
    args = p.parse_args()

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    raw = _obtain_input(args, out)
    train, val, test = split_bytes(raw)
    splits = {"train": train, "val": val, "test": test}
    for name, data in splits.items():
        (out / f"{name}.bin").write_bytes(data)

    manifest: dict[str, object] = {
        "dataset": "enwik8",
        "sizes": {"train": len(train), "val": len(val), "test": len(test)},
        "sha256": {name: sha256_bytes(data) for name, data in splits.items()},
    }
    if not args.skip_ubm:
        ubm_bytes = train if args.ubm_train_bytes is None else train[: args.ubm_train_bytes]
        print(f"training UBM on {len(ubm_bytes)} training bytes ...")
        tok = UBM.train(
            ubm_bytes,
            max_compounds=args.max_compounds,
            max_len=args.max_len,
            min_occ=args.min_occ,
            mu=args.mu,
        )
        tok.save(out / "ubm.json")
        # Sanity round-trip on a small validation sample (no fitting).
        sample = val[: min(len(val), 10000)]
        if tok.decode(tok.encode(sample)) != sample:
            raise SystemExit("UBM round-trip validation sample failed")
        manifest["ubm"] = {
            "path": "ubm.json",
            "vocab_size": tok.vocab_size,
            "atoms": len(tok.atoms),
            "compounds": len(tok.compounds),
            "training_fingerprint": tok.training_fingerprint,
            "config": tok.config,
            "trained_on_bytes": len(ubm_bytes),
        }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"wrote splits + manifest to {out}")


if __name__ == "__main__":
    main()
