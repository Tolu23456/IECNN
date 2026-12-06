"""Teacher-forced binding tests: does the model retrieve the ORDER of an
earlier name, or only boost bytes it has recently seen?

Free-running probes (`probe_ts_generalize.py`, `probe_copy_prime.py`) conflate
two things: whether the model *can* read the name out of the context, and
whether the decoder *chooses* to keep writing the same story instead of
restarting. This probe removes the decoder entirely.

Base test (`lag`).  For each held-out name pair (A, B) build four prefixes that
are byte-identical up to the test position:

    lead = "Once upon a time, there was a {animal} named {X}. "
    gap  = "The {animal} was very {adj} and liked to {verb}. "      (no name)
    tail = "{T} lived near the {place}."

    (X=A, T=A)   same   -- the name in context is the one to predict
    (X=A, T=B)   swap   -- a different, equally novel name
    (X=B, T=B)   same
    (X=B, T=A)   swap

The four share prefix, gap, animal, adjective, verb and place; same/swap have
the same target multiset, so the name prior cancels. But `swap` targets a name
whose BYTES ARE ABSENT from the context, while `same` targets one whose bytes
are present, so a bag-of-bytes / recency effect alone produces same < swap.
That is the confound.

Order control (`anagram`).  Replace B by AA, a permutation of A's own letters.
Then the two conditions have the SAME context byte multiset and the SAME target
byte multiset, and differ only in the ORDER of those bytes:

    (X=A,  T=A )  same
    (X=A,  T=AA)  anag
    (X=AA, T=AA)  same
    (X=AA, T=A )  anag

A bag/recency model is blind to this and must show delta = 0. A model that
retrieves the name it saw shows bits(same) < bits(anag).

Also reports the introduction position (first mention, nothing before it in
context) and a no-gap variant, so a positive result can be separated from
short-range echo.

Usage:
  PYTHONPATH=. python3 scripts/probe_copy_teacher.py base.pt best_copy.pt last_copy.pt
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import zlib

import torch

from models.iecnn import build_iecnn
from scripts.finetune_ts_copyname import novel_names
from scripts.finetune_ts_names import ADJS, ANIMALS, PLACES, VERBS

V = 256
NAMES_SEED = 4242
N_PAIRS = 20


def load(path: str, device):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    model = build_iecnn(ck["cfg"], V).to(device)
    model.load_state_dict(ck["state_dict"])
    model.eval()
    return model, ck


def anagram(name: str, salt: int = 0) -> str:
    """Same letters, different order, different first letter.

    Only the lowercase body is shuffled and the first char is re-capitalised,
    so the result keeps the same capitalisation structure (one leading upper,
    everything else lower) as the original. That matters: a lowercase target
    would be distinguishable by case alone instead of by order.
    """
    rng = random.Random(zlib.crc32((name + str(salt)).encode()))
    letters = list(name[0].lower() + name[1:])   # the full multiset
    for _ in range(1000):
        rng.shuffle(letters)
        cand = letters[0].upper() + "".join(letters[1:])
        if cand.lower() != name.lower() and cand[0] != name[0]:
            return cand
    return name[1:] + name[0]


def make_rows() -> list[dict]:
    names = novel_names(NAMES_SEED, 2 * N_PAIRS)
    rows = []
    for i in range(N_PAIRS):
        a, b = names[2 * i], names[2 * i + 1]
        rows.append({"a": a, "b": b, "aa": anagram(a), "bb": anagram(b),
                     "animal": ANIMALS[i % len(ANIMALS)],
                     "adj": ADJS[i % len(ADJS)],
                     "verb": VERBS[i % len(VERBS)],
                     "place": PLACES[i % len(PLACES)]})
    return rows


@torch.no_grad()
def bits_at(model, seq: str, start: int, n_bytes: int, device) -> list[float]:
    """-log2 p for seq[start:start+n_bytes] given seq[:start], one value each."""
    raw = seq.encode("utf-8")
    if len(raw) > 256:
        raise ValueError(f"sequence {len(raw)} B exceeds the 256-byte window")
    if start <= 0:
        raise ValueError("test position must have at least one context byte")
    ids = torch.tensor(list(raw), dtype=torch.long,
                       device=device).unsqueeze(0)
    lp = model(ids)["final_log_probs"][0]      # [T, V]; lp[t] predicts t+1
    out = []
    for j in range(n_bytes):
        t = start + j - 1                      # logits predicting start+j
        tgt = ids[0, start + j].item()
        out.append(-lp[t, tgt].item() / math.log(2))
    return out


def conditions(row: dict, mode: str) -> list[tuple[str, str, str]]:
    """[(context-name, target-name, label)] for one row."""
    if mode == "lag":
        a, b = row["a"], row["b"]
        return [(a, a, "same"), (a, b, "other"),
                (b, b, "same"), (b, a, "other")]
    a, aa, b, bb = row["a"], row["aa"], row["b"], row["bb"]
    return [(a, a, "same"), (a, aa, "other"),
            (aa, aa, "same"), (aa, a, "other"),
            (b, b, "same"), (b, bb, "other"),
            (bb, bb, "same"), (bb, b, "other")]


def score(model, rows, device, gap: str, mode: str,
          lower: bool = False) -> dict:
    acc = {"same_first": [], "other_first": [],
           "same_name": [], "other_name": [], "intro_first": []}
    for row in rows:
        # `lower` removes the case confound in the anagram control: in mixed
        # case the context's only UPPER first byte is the name's, so a
        # capitalised anagram target is penalised for a case-frequency reason
        # that has nothing to do with order. Lowercasing everything makes the
        # two conditions identical in every byte count.
        r = ({k: (v.lower() if isinstance(v, str) else v)
              for k, v in row.items()} if lower else row)
        mid = gap.format(**r)
        for ctx, tgt, label in conditions(r, mode):
            head = f"Once upon a time, there was a {r['animal']} named {ctx}. "
            head += mid
            start = len(head.encode())
            nb = len(tgt.encode())
            key = "same" if label == "same" else "other"
            acc[f"{key}_first"].append(
                bits_at(model, head + tgt, start, 1, device)[0])
            acc[f"{key}_name"].append(
                sum(bits_at(model, head + tgt, start, nb, device)) / nb)
        intro = f"Once upon a time, there was a {r['animal']} named "
        acc["intro_first"].append(
            bits_at(model, intro + r["a"], len(intro.encode()), 1,
                    device)[0])
    m = lambda xs: sum(xs) / max(len(xs), 1)
    sf, of = m(acc["same_first"]), m(acc["other_first"])
    sn, on = m(acc["same_name"]), m(acc["other_name"])
    return {"n": len(acc["same_first"]),
            "same_first": round(sf, 3), "other_first": round(of, 3),
            "delta_first": round(of - sf, 3),
            "same_name": round(sn, 3), "other_name": round(on, 3),
            "delta_name": round(on - sn, 3),
            "intro_first": round(m(acc["intro_first"]), 3)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpts", nargs="+")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device", dev, flush=True)
    rows = make_rows()
    variants = [
        ("lag50", "The {animal} was very {adj} and liked to {verb}. ", "lag",
         False),
        ("lag0", "", "lag", False),
        ("anag50", "The {animal} was very {adj} and liked to {verb}. ",
         "anagram", False),
        ("lcase_lag50", "The {animal} was very {adj} and liked to {verb}. ",
         "lag", True),
        ("lcase_anag50", "The {animal} was very {adj} and liked to {verb}. ",
         "anagram", True),
    ]
    report = {"pairs": len(rows), "checkpoints": {}}
    for path in args.ckpts:
        model, ck = load(path, dev)
        name = os.path.basename(path)
        block = {"n_dots": ck["cfg"]["model"].get("n_dots"), "variants": {}}
        print(f"\n##### {name}  dots {block['n_dots']}", flush=True)
        print(f"  {'variant':7s} {'same':>6s} {'other':>6s} {'delta':>6s}"
              f" {'name(same/other)':>18s} {'intro':>6s}", flush=True)
        for vname, gap, mode, lower in variants:
            s = score(model, rows, dev, gap, mode, lower)
            block["variants"][vname] = s
            print(f"  {vname:7s} {s['same_first']:6.2f} {s['other_first']:6.2f}"
                  f" {s['delta_first']:+6.2f} "
                  f"{s['same_name']:8.2f}/{s['other_name']:.2f}   "
                  f"{s['intro_first']:6.2f}", flush=True)
        report["checkpoints"][name] = block
    if args.out:
        with open(args.out, "w") as f:
            json.dump(report, f, indent=1)
        print("wrote", args.out, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
