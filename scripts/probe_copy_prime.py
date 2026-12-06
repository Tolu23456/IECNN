"""Copy-initiation vs copy-continuation, on a held-out name set.

The **B** probe in `probe_ts_generalize.py` asks one question -- does a novel
name from the prompt survive into the continuation -- and a 0 answers it
ambiguously. Two very different failures produce a 0:

  * INITIATION: the model never starts writing the name, because nothing in the
    prompt says "this byte here"; or
  * CONTINUATION: it starts, but cannot reproduce the following bytes.

The suffix-copy channel can only do the second: it copies the byte after a
matching suffix, so once the context ends with "Q" and a "Q" occurred earlier,
it can emit "u", then "Qu" -> "u", and so on. It cannot produce the FIRST
letter of a name from a cue like "the protagonist's name".

So: generate unprimed, then primed with the name's first k bytes, and score
strict continuation. If priming fixes it, initiation is the missing piece and
no amount of extra data will fix the first byte. Also measures echo (longest
common substring with the prompt): a model that passes by repeating the prompt
is not retrieving the entity.

Usage:
  PYTHONPATH=. python3 scripts/probe_copy_prime.py base.pt c1_best.pt c1_last.pt
"""
from __future__ import annotations

import argparse
import json
import os

import torch

from models.generate import generate_bytes
from models.iecnn import build_iecnn
from scripts.finetune_ts_copyname import (ADJS, ANIMALS, PLACES, VERBS,
                                          novel_names)

V = 256
CTX = 256
NGEN = 96

# A larger, fixed instrument than the 7-entity B set: 16 one-name prompts and
# 4 two-name prompts (24 entities), every name unique and never in any corpus.
NAMES_SEED = 777


def build_prompts() -> list[dict]:
    uniq = novel_names(NAMES_SEED, 24)
    adjs = ["happy", "little", "brave", "kind", "curious", "shy", "clever",
            "gentle", "merry", "quiet", "sunny", "busy"]
    animals = ANIMALS
    places = PLACES
    verbs = VERBS
    rows = []
    for i, n in enumerate(uniq[:16]):
        rows.append({"name": n, "prompt":
                     f"Once upon a time, there was a {adjs[i % len(adjs)]} "
                     f"{animals[i % len(animals)]} named {n}. {n} lived near "
                     f"the {places[i % len(places)]}. {n} loved to "
                     f"{verbs[i % len(verbs)]}."})
    pair = uniq[16:24]
    for j in range(0, len(pair) - 1, 2):
        a, b = pair[j], pair[j + 1]
        rows.append({"name": a, "second": b,
                     "prompt": f"{a} and {b} were best friends. They lived "
                               f"near the {places[j % len(places)]}. Every "
                               f"day, {a} and {b} played together. One "
                               f"morning, {a}"})
    return rows


def load(path: str, device):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    model = build_iecnn(ck["cfg"], V).to(device)
    model.load_state_dict(ck["state_dict"])
    model.eval()
    return model, ck


@torch.no_grad()
def gen(model, prompt: str, n: int, device) -> bytes:
    p = prompt.encode("utf-8")[:CTX]
    x = torch.tensor(list(p), dtype=torch.long, device=device).unsqueeze(0)
    return generate_bytes(model, x, n, mode="greedy", ctx=CTX, seed=1234)


def lcs_sub(a: bytes, b: bytes) -> int:
    """Longest common SUBSTRING (not subsequence): echo is a contiguous copy."""
    import difflib
    m = difflib.SequenceMatcher(None, a, b, autojunk=False)
    return m.find_longest_match(0, len(a), 0, len(b)).size


def score(model, rows, device, k: int) -> dict:
    hits = echo = 0
    out_rows = []
    for r in rows:
        name = r["name"]
        prompt = r["prompt"]
        prime = name[:k].encode()
        p = prompt + prime.decode()
        y = gen(model, p, NGEN, device)
        want = name.encode()[k:]
        # Unprimed: the name may appear anywhere in the continuation.
        # Primed: only an IMMEDIATE continuation counts, because echo would
        # otherwise be scored as retrieval.
        hit = (name.encode() in y) if k == 0 else y.startswith(want)
        lcs = lcs_sub(y, prompt.encode())
        echo += lcs >= 20
        hits += hit
        out_rows.append({"name": name, "prime": k, "hit": bool(hit),
                         "out": y.decode("utf-8", "replace"),
                         "lcs": lcs})
    return {"prime": k, "hit": hits, "n": len(rows),
            "rate": hits / max(len(rows), 1),
            "echo_rate": echo / max(len(rows), 1),
            "rows": out_rows}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpts", nargs="+")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device", dev, flush=True)
    rows = build_prompts()
    print("prompts", len(rows), "names",
          sorted({r["name"] for r in rows}), flush=True)
    report = {"prompts": rows, "checkpoints": {}}
    for path in args.ckpts:
        model, ck = load(path, dev)
        name = os.path.basename(path)
        block = {"n_dots": ck["cfg"]["model"].get("n_dots"), "prime": {}}
        print(f"\n##### {name} dots {block['n_dots']}", flush=True)
        for k in (0, 1, 2):
            s = score(model, rows, dev, k)
            block["prime"][str(k)] = s
            print(f"  prime={k}  continuation {s['hit']}/{s['n']} "
                  f"= {s['rate']:.2f}  echo {s['echo_rate']:.2f}", flush=True)
            for r in s["rows"][:4]:
                print(f"    {r['name']:9s} hit={int(r['hit'])} lcs={r['lcs']:3d}"
                      f"  {r['out'][:70]!r}", flush=True)
        report["checkpoints"][name] = block
    if args.out:
        with open(args.out, "w") as f:
            json.dump(report, f, indent=1)
        print("wrote", args.out, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
