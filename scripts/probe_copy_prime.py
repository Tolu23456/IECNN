"""Free-running recall: after the name is introduced, ask for it, and prime
0/1/2 of its bytes.

The teacher-forced probe (`probe_copy_teacher.py`) measures whether the weights
can retrieve an earlier name. This one measures whether the DECODER does it
when the continuation is a direct question, and it has a built-in chance
control: the same question is also asked about a name that is NOT in the
context, so a model that answers by inventing a plausible name scores on both
and a model that reads the context scores only on the first.

Prompt (the `ctx` name is the only name in it):

    Once upon a time, there was a {adj} {animal} named {ctx}.
    {ctx} lived near the {place}. One day, a friend asked,
    "What is your name?" The {animal} smiled and said, "My name is

then `k` bytes of the target name are appended and the model continues. A hit
is an immediate, whitespace-tolerant continuation with the rest of the target.

    same  ctx = target      -- answer is in the context
    swap  ctx = some other  -- answer is not in the context (chance control)

An earlier version of this probe appended the prime to a prompt that already
contained the name three times and ended at a story boundary; the model then
continued a new story, so 0/20 at every k was a statement about the prompt, not
the model. This version puts the test at the answer position.

Usage:
  PYTHONPATH=. python3 scripts/probe_copy_prime.py base.pt best_copy.pt last_copy.pt
"""
from __future__ import annotations

import argparse
import json
import os

import torch

from models.generate import generate_bytes
from models.iecnn import build_iecnn
from scripts.finetune_ts_copyname import novel_names
from scripts.finetune_ts_names import ADJS, ANIMALS, PLACES

V = 256
CTX = 256
NGEN = 48


def build_rows(n: int = 20, seed: int = 777,
               exclude: set | None = None) -> list[dict]:
    # `exclude` is the training corpus's name set.  The generator's name space
    # is finite, so a disjoint seed can still collide; an unfiltered collision
    # would let memorisation masquerade as copying, which is the whole test.
    names = novel_names(seed, n + 1, exclude)
    rows = []
    for i in range(n):
        rows.append({"name": names[i], "other": names[(i + 1) % (n + 1)],
                     "adj": ADJS[i % len(ADJS)],
                     "animal": ANIMALS[i % len(ANIMALS)],
                     "place": PLACES[i % len(PLACES)]})
    return rows


def load(path: str, device):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    model = build_iecnn(ck["cfg"], V).to(device)
    model.load_state_dict(ck["state_dict"])
    model.eval()
    return model, ck


@torch.no_grad()
def gen(model, prompt: str, n: int, device) -> bytes:
    p = prompt.encode("utf-8")[-CTX:]
    x = torch.tensor(list(p), dtype=torch.long, device=device).unsqueeze(0)
    return generate_bytes(model, x, n, mode="greedy", ctx=CTX, seed=1234)


def prompt_for(r: dict, ctx: str) -> str:
    return (f"Once upon a time, there was a {r['adj']} {r['animal']} named "
            f"{ctx}. {ctx} lived near the {r['place']}. One day, a friend "
            f"asked, \"What is your name?\" The {r['animal']} smiled and "
            f"said, \"My name is")


def score(model, rows, device, k: int, same: bool) -> dict:
    hits = echo = 0
    out_rows = []
    for r in rows:
        ctx = r["name"] if same else r["other"]
        target = r["name"]
        prime = (" " + target[:k]) if k else ""
        p = prompt_for(r, ctx) + prime
        y = gen(model, p, NGEN, device)
        want = target[k:].encode()
        hit = y.lstrip(b' \n"\'').startswith(want)
        # echo == the whole prompt tail is replayed, i.e. the answer is not a
        # new production but a copy of what the prompt already said
        echo += (ctx.encode() in y and target == ctx)
        hits += hit
        out_rows.append({"name": target, "ctx": ctx, "same": same,
                         "prime": k, "hit": bool(hit),
                         "out": y.decode("utf-8", "replace")})
    return {"prime": k, "same": same, "hit": hits, "n": len(rows),
            "rate": round(hits / max(len(rows), 1), 3),
            "echo_rate": round(echo / max(len(rows), 1), 3), "rows": out_rows}


def _label(path: str) -> str:
    """Unique report key for a checkpoint path.

    Two fine-tunes both save `best_copy.pt`, and scoring them in one run used
    to overwrite one result in the JSON (the dict key was the basename). The
    last three path segments ("kernel/copy/file.pt") are unique in the Kaggle
    mount and still readable for local paths.
    """
    parts = [p for p in path.split(os.sep) if p]
    return "/".join(parts[-3:]) if len(parts) >= 3 else path


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpts", nargs="+")
    ap.add_argument("--out", default=None)
    ap.add_argument("--exclude-names", default=None,
                    help="file with one training-corpus name per line")
    args = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device", dev, flush=True)
    exclude = None
    if args.exclude_names:
        with open(args.exclude_names) as f:
            exclude = {ln.strip() for ln in f if ln.strip()}
        print("excluded training names", len(exclude), flush=True)
    rows = build_rows(exclude=exclude)
    print("names", [r["name"] for r in rows], flush=True)
    report = {"excluded": bool(exclude),
              "rows": [{k: r[k] for k in ("name", "other", "animal")}
                       for r in rows], "checkpoints": {}}
    for path in args.ckpts:
        model, ck = load(path, dev)
        name = _label(path)
        block = {"path": path,
                 "n_dots": ck["cfg"]["model"].get("n_dots"), "same": {},
                 "swap": {}}
        print(f"\n##### {name}  dots {block['n_dots']}", flush=True)
        for same in (True, False):
            key = "same" if same else "swap"
            for k in (0, 1, 2):
                s = score(model, rows, dev, k, same)
                block[key][str(k)] = s
                print(f"  {key} prime={k}  {s['hit']:2d}/{s['n']}"
                      f" = {s['rate']:.2f}  echo {s['echo_rate']:.2f}",
                      flush=True)
                for r in s["rows"][:2]:
                    print(f"    {r['name']:9s} hit={int(r['hit'])}"
                          f"  {r['out'][:60]!r}", flush=True)
        report["checkpoints"][name] = block
    if args.out:
        with open(args.out, "w") as f:
            json.dump(report, f, indent=1)
        print("wrote", args.out, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
