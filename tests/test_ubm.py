"""UBM reference tests (G0)."""
from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from iecnn.ubm import (  # noqa: E402
    ATOM_OFFSET,
    BYTE_OFFSET,
    PAD_ID,
    BOS_ID,
    END_ID,
    UBM,
)


class TestUBM(unittest.TestCase):
    def test_vocab_layout(self) -> None:
        tok = UBM(atoms=["A", "B"])
        self.assertEqual((PAD_ID, BOS_ID, END_ID), (0, 1, 2))
        self.assertEqual(BYTE_OFFSET, 3)
        self.assertEqual(tok.atom_to_id["A"], ATOM_OFFSET)
        self.assertEqual(tok.atom_to_id["B"], ATOM_OFFSET + 1)
        self.assertEqual(tok.vocab_size, ATOM_OFFSET + 2)
        self.assertEqual(tok.decode(tok.encode(b"AB")), b"AB")

    def test_roundtrip_corpus_and_unseen(self) -> None:
        train = b"ABC ABCDE ABC ABCDE ABC ABCDE " * 8
        tok = UBM.train(train, max_compounds=6, max_len=5, min_occ=2, mu=1.0)
        # training data
        self.assertEqual(tok.decode(tok.encode(train)), train)
        # unseen Unicode, emoji, invalid UTF-8, NUL and empty input
        samples = [
            b"",
            b"\x00\x01\xff\xfe invalid \xc3\x28 bytes",
            "Hello, world! unseen: \U0001F600 café — ✓".encode("utf-8"),
            bytes(range(256)),
        ]
        for sample in samples:
            ids = tok.encode(sample)
            self.assertEqual(tok.decode(ids), sample, sample[:20])
            self.assertTrue(all(0 <= i < tok.vocab_size for i in ids))

    def test_learning_creates_compound_and_reduces_tokens(self) -> None:
        tok = UBM.train(b"ABCDE" * 100, max_compounds=4, max_len=5, min_occ=2, mu=1.0)
        self.assertGreater(len(tok.compounds), 0)
        ids = tok.encode(b"ABCDE")
        self.assertLess(len(ids), 5)
        self.assertEqual(tok.decode(ids), b"ABCDE")
        # every child is a smaller ID and every flat expansion is unique
        flat_seen = set()
        for idx, rec in enumerate(tok.compounds):
            cid = tok.compound_offset + idx
            for child in rec.children:
                self.assertLess(child, cid)
            flat = tok.flat_atoms[cid]
            self.assertNotIn(flat, flat_seen)
            flat_seen.add(flat)

    def test_deterministic_training(self) -> None:
        data = b"the quick brown fox jumps over the lazy dog. " * 20
        a = UBM.train(data, max_compounds=8, max_len=4, min_occ=2, mu=1.5)
        b = UBM.train(data, max_compounds=8, max_len=4, min_occ=2, mu=1.5)
        self.assertEqual(a.to_dict()["compounds"], b.to_dict()["compounds"])
        self.assertEqual(a.encode(data), b.encode(data))

    def test_fewest_bases_longest_left_and_lowest_id(self) -> None:
        base = UBM(atoms=["A", "B", "C"])
        A, B, C = (base.atom_to_id[c] for c in "ABC")
        # AB and BC both use 2 bases for ABC; longest-left picks AB first.
        obj = base.to_dict()
        obj["compounds"] = [[A, B], [B, C]]
        tok = UBM.from_dict(obj)
        AB = tok.compound_offset
        self.assertEqual(tok.encode(b"ABC"), [AB, C])
        # ABC as one base beats AB+C
        obj3 = tok.to_dict()
        obj3["compounds"] = [[A, B], [B, C], [AB, C]]
        tok = UBM.from_dict(obj3)
        ABC = tok.compound_offset + 2
        self.assertEqual(tok.encode(b"ABC"), [ABC])

    def test_save_load(self) -> None:
        train = b"alpha beta gamma alpha beta gamma " * 10
        tok = UBM.train(train, max_compounds=12, max_len=4, min_occ=2, mu=1.2)
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "ubm.json"
            tok.save(path)
            loaded = UBM.load(path)
            self.assertEqual(loaded.to_dict(), tok.to_dict())
            sample = train + b" unseen \xf0\x9f\x98\x80 \xff"
            self.assertEqual(loaded.encode(sample), tok.encode(sample))
            self.assertEqual(loaded.decode(loaded.encode(sample)), sample)
            # plain JSON serialisable
            json.loads(path.read_text(encoding="utf-8"))

    def test_no_duplicate_bases(self) -> None:
        tok = UBM.train(b"abababababab" * 5, max_compounds=10, max_len=4, min_occ=2, mu=0.5)
        flats = [tok.flat_atoms[i] for i in range(tok.compound_offset, tok.vocab_size)]
        self.assertEqual(len(flats), len(set(flats)))


if __name__ == "__main__":
    unittest.main()
