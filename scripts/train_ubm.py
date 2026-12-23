#!/usr/bin/env python3
"""Train, inspect, encode and decode with a UBM tokenizer."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from iecnn.ubm import UBM  # noqa: E402


def cmd_train(args: argparse.Namespace) -> None:
    data = Path(args.input).read_bytes()
    tok = UBM.train(
        data,
        max_compounds=args.max_compounds,
        max_len=args.max_len,
        min_occ=args.min_occ,
        mu=args.mu,
        min_gain=args.min_gain,
        verbose=args.verbose,
    )
    tok.save(args.output)
    check = tok.decode(tok.encode(data))
    if check != data:
        raise SystemExit("round-trip check failed")
    print(
        f"saved {args.output}: vocab={tok.vocab_size} atoms={len(tok.atoms)} "
        f"compounds={len(tok.compounds)} train_bytes={len(data)}"
    )


def cmd_info(args: argparse.Namespace) -> None:
    tok = UBM.load(args.model)
    print(
        f"vocab={tok.vocab_size} atoms={len(tok.atoms)} compounds={len(tok.compounds)} "
        f"fingerprint={tok.training_fingerprint[:12]}"
    )
    for idx, rec in enumerate(tok.compounds[: args.show]):
        cid = tok.compound_offset + idx
        print(cid, "->", rec.children, tok.spelling_bytes[cid][:80])


def cmd_encode(args: argparse.Namespace) -> None:
    tok = UBM.load(args.model)
    ids = tok.encode(Path(args.input).read_bytes())
    Path(args.output).write_text(json.dumps(ids), encoding="utf-8")
    print(f"wrote {len(ids)} ids to {args.output}")


def cmd_decode(args: argparse.Namespace) -> None:
    tok = UBM.load(args.model)
    ids = json.loads(Path(args.input).read_text(encoding="utf-8"))
    Path(args.output).write_bytes(tok.decode(ids))
    print(f"wrote {args.output}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)

    t = sub.add_parser("train")
    t.add_argument("--input", required=True, help="training bytes only")
    t.add_argument("--output", required=True)
    t.add_argument("--max-compounds", type=int, default=512)
    t.add_argument("--max-len", type=int, default=6)
    t.add_argument("--min-occ", type=int, default=2)
    t.add_argument("--mu", type=float, default=2.0)
    t.add_argument("--min-gain", type=float, default=0.0)
    t.add_argument("--verbose", action="store_true")
    t.set_defaults(func=cmd_train)

    i = sub.add_parser("info")
    i.add_argument("--model", required=True)
    i.add_argument("--show", type=int, default=10)
    i.set_defaults(func=cmd_info)

    e = sub.add_parser("encode")
    e.add_argument("--model", required=True)
    e.add_argument("--input", required=True)
    e.add_argument("--output", required=True)
    e.set_defaults(func=cmd_encode)

    d = sub.add_parser("decode")
    d.add_argument("--model", required=True)
    d.add_argument("--input", required=True, help="JSON list of base IDs")
    d.add_argument("--output", required=True)
    d.set_defaults(func=cmd_decode)

    args = p.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
