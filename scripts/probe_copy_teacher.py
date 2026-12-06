"""Teacher-forced binding test: is a LATER mention of a name cheaper than a
DIFFERENT name at the identical position?

Free-running probes (`probe_ts_generalize.py`, `probe_copy_prime.py`) conflate
two things: whether the model *can* read the name out of the context, and
whether the decoder *chooses* to keep writing the same story instead of
restarting. This probe removes the decoder entirely.

For each held-out name pair (A, B) we build four prefixes that are byte-identical
up to the test position:

    lead = "Once upon a time, there was a {animal} named {X}. "
    gap  = "The {animal} was very {adj} and liked to {verb}. "      (no name)
    tail = "{T} lived near the {place}."

    (X=A, T=A)   same   -- the name in context is the one to predict
    (X=A, T=B)   swap   -- a different, equally novel name
    (X=B, T=B)   same
    (X=B, T=A)   swap

The four share prefix, gap, animal, adjective, verb and place; same/swap
therefore have the SAME multiset of target names, so the comparison is not
confounded by the name prior. A model with instance binding must assign more
probability to the name it has seen, i.e. bits(same) < bits(swap).

Also reports the introduction position (first mention, no prior in context) and
a no-gap variant, so a positive result can be separated from short-range echo.

Usage:
  PYTHONPATH=. python3 scripts/probe_copy_teacher.py base.pt best_copy.pt last_copy.pt
"""
from __future__ import annotations

import argparse
import json
import math
import os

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


def make_rows() -> list[dict]:
    names = novel_names(NAMES_SEED, 2 * N_PAIRS)
    rows = []
    for i in range(N_PAIRS):
        a, b = names[2 * i], names[2 * i + 1]
        rows.append({"a": a, "b": b,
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
    ids = torch.tensor(list(raw), dtype=torch.long,
                       device=device).unsqueeze(0)
    lp = model(ids)["final_log_probs"][0]      # [T, V]; lp[t] predicts t+1
    if start <= 0:
        raise ValueError("test position must have at least one context byte")
    out = []
    for j in range(n_bytes):
        t = start + j - 1                      # logits predicting start+j
        tgt = ids[0, start + j].item()
        out.append(-lp[t, tgt].item() / math.log(2))
    return out


def score(model, rows, device, gap: str) -> dict:
    acc = {"same_first": [], "swap_first": [],
           "same_name": [], "swap_name": [], "intro_first": []}
    for r in rows:
        a, b = r["a"], r["b"]
        lead = {"a": f"Once upon a time, there was a {r['animal']} named {a}. ",
                "b": f"Once upon a time, there was a {r['animal']} named {b}. "}
        mid = gap.format(**r)
        for ctx, tgt in (("a", "a"), ("a", "b"), ("b", "b"), ("b", "a")):
            name = a if tgt == "a" else b
            head = lead[ctx] + mid
            start = len(head.encode())
            nb = len(name.encode())
            first = bits_at(model, head + name, start, 1, device)
            full = bits_at(model, head + name, start, nb, device)
            key = "same" if ctx == tgt else "swap"
            acc[f"{key}_first"].append(first[0])
            acc[f"{key}_name"].append(sum(full) / nb)
            # introduction: same name, but with nothing before it in context
            intro = f"Once upon a time, there was a {r['animal']} named "
            acc["intro_first"].append(
                bits_at(model, intro + name, len(intro.encode()), 1, device)[0])
    m = lambda xs: sum(xs) / max(len(xs), 1)
    same_f, swap_f = m(acc["same_first"]), m(acc["swap_first"])
    same_n, swap_n = m(acc["same_name"]), m(acc["swap_name"])
    return {"n": len(acc["same_first"]),
            "same_first": round(same_f, 3), "swap_first": round(swap_f, 3),
            "delta_first": round(swap_f - same_f, 3),
            "same_name": round(same_n, 3), "swap_name": round(swap_n, 3),
            "delta_name": round(swap_n - same_n, 3),
            "intro_first": round(m(acc["intro_first"]), 3)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpts", nargs="+")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device", dev, flush=True)
    rows = make_rows()
    gaps = {"gap50": "The {animal} was very {adj} and liked to {verb}. ",
            "gap0": ""}
    report = {"pairs": len(rows), "gap": gaps, "checkpoints": {}}
    for path in args.ckpts:
        model, ck = load(path, dev)
        name = os.path.basename(path)
        block = {"n_dots": ck["cfg"]["model"].get("n_dots"), "variants": {}}
        print(f"\n##### {name}  dots {block['n_dots']}", flush=True)
        print(f"  {'variant':6s} {'same':>6s} {'swap':>6s} {'delta':>6s}"
              f" {'name(same/swap)':>18s} {'intro':>6s}", flush=True)
        for gname, gap in gaps.items():
            s = score(model, rows, dev, gap)
            block["variants"][gname] = s
            print(f"  {gname:6s} {s['same_first']:6.2f} {s['swap_first']:6.2f}"
                  f" {s['delta_first']:+6.2f} "
                  f"{s['same_name']:8.2f}/{s['swap_name']:.2f}   "
                  f"{s['intro_first']:6.2f}", flush=True)
        report["checkpoints"][name] = block
    if args.out:
        with open(args.out, "w") as f:
            json.dump(report, f, indent=1)
        print("wrote", args.out, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
