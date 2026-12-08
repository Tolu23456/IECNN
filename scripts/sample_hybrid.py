"""Free-running generation for the token-in / byte-out hybrid.

The hybrid is teacher-forced, so until now it could not answer the one question
the copy-name result cares about: can it emit the FIRST byte of a name it has
just seen?  This probe generates one byte at a time from the byte head at the
last base position, rebuilds the base ids with `StreamTokenizer` (frozen merged
chunks + raw-byte open tail), and scores the same prompt/swap grid as
`probe_copy_prime.py`, so the numbers are directly comparable:

    k=0 is the initiation test.  On the byte-level copy-name base it is 0/20.

Byte-at-a-time is deliberate for the first probe: it is exact (the model's
first-byte distribution is used as trained) and it isolates capability from the
still-unbuilt multi-byte base decoder.  Throughput is NOT what this measures.

Usage:
  PYTHONPATH=. python3 scripts/sample_hybrid.py --ckpt hybrid.pt \
      --vocab UBM/vocab_v4.json --names-used used_names.txt --out recall.json
"""
from __future__ import annotations

import argparse
import json
import math

import torch

from models.base_embed import CompositionalBaseEmbedding
from models.base_out import ByteOutDecoder
from models.iecnn import build_iecnn
from models.stream_tokenizer import StreamTokenizer
from UBM.tokenizer import UBM
from scripts.finetune_ts_copyname import novel_names
from scripts.probe_copy_prime import build_rows, prompt_for

V = 256
DEBUG = [False]


class Hybrid(torch.nn.Module):
    def __init__(self, cfg, ubm, decoder_copy: int = 3):
        super().__init__()
        self.model = build_iecnn(cfg, V)
        self.base_embed = CompositionalBaseEmbedding(ubm, int(cfg["model"]["d"]))
        self.decoder = ByteOutDecoder(ubm, int(cfg["model"]["d_s"]),
                                      d_emb=int(cfg["model"]["d"]),
                                      suffix_copy=decoder_copy)


def load(path: str, vocab: str, device):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    ubm = UBM.load(vocab)
    if ck.get("vocab_size") not in (None, len(ubm.bases)):
        raise SystemExit(f"vocab mismatch: ckpt {ck['vocab_size']} bases, "
                         f"{vocab} has {len(ubm.bases)}")
    m = Hybrid(ck["cfg"], ubm,
               decoder_copy=ck.get("decoder_copy", 3)).to(device)
    missing, unexpected = m.load_state_dict(ck["state_dict"], strict=False)
    # A missing gate or head would otherwise be a randomly initialised
    # component and the probe would silently measure the wrong model.
    if missing or unexpected:
        raise SystemExit(f"checkpoint mismatch: missing {missing[:4]}, "
                         f"unexpected {unexpected[:4]}")
    m.eval()
    return m, ubm, ck


def window_bytes(ubm, ids) -> bytes:
    return b"".join(ubm.bases[int(i)].bytes for i in ids)


@torch.no_grad()
def gen_bytes(model, ubm, prompt: str, n: int, tbases: int, device,
              greedy: bool = True, seed: int = 1234,
              debug: bool = False) -> bytes:
    st = StreamTokenizer(ubm)
    st.push(prompt)
    g = torch.Generator(device="cpu").manual_seed(seed)
    out = bytearray()
    for _ in range(n):
        ids = st.ids()[-tbases:]
        x = torch.tensor(ids, dtype=torch.long, device=device).unsqueeze(0)
        rows = model.base_embed(x, model.model.embed.weight)
        h = model.model(x, rows=rows)["region_outputs"][-1]["region_summary"]
        stream = torch.tensor(list(window_bytes(ubm, ids)),
                              dtype=torch.long, device=device).unsqueeze(0)
        log_p = model.decoder.first_byte_logp(h[:, -1:], stream)
        if greedy:
            b = int(log_p[0].argmax())
        else:
            p = log_p[0].exp().double().cpu()
            b = int(torch.multinomial(p, 1, generator=g))
        if debug and len(out) < 3:
            top = torch.topk(log_p[0, 0], 5)
            print("DBG step", len(out), "nbase", len(ids),
                  "tail", repr(st._tail), flush=True)
            for v, i in zip(top.values.tolist(), top.indices.tolist()):
                print(f"    {i:3d} {bytes([i])!r:8s} p={math.exp(v):.3f}",
                      flush=True)
        out.append(b)
        st.push_bytes(bytes([b]))
    return bytes(out)


def score(model, ubm, rows, device, k: int, same: bool, ngen: int,
          tbases: int, greedy: bool) -> dict:
    hits = echo = 0
    out_rows = []
    for r in rows:
        ctx = r["name"] if same else r["other"]
        target = r["name"]
        prime = (" " + target[:k]) if k else ""
        p = prompt_for(r, ctx) + prime
        y = gen_bytes(model, ubm, p, ngen, tbases, device, greedy=greedy,
                      debug=DEBUG[0])
        DEBUG[0] = False   # instrument the first prompt only
        want = target[k:].encode()
        hit = y.lstrip(b' \n"\'').startswith(want)
        echo += (ctx.encode() in y and target == ctx)
        hits += hit
        out_rows.append({"name": target, "ctx": ctx, "same": same,
                         "prime": k, "hit": bool(hit),
                         "out": y.decode("utf-8", "replace")})
    return {"prime": k, "same": same, "hit": hits, "n": len(rows),
            "rate": round(hits / max(len(rows), 1), 3),
            "echo_rate": round(echo / max(len(rows), 1), 3), "rows": out_rows}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--vocab", required=True)
    ap.add_argument("--exclude-names", default=None)
    ap.add_argument("--tbases", type=int, default=256)
    ap.add_argument("--names", type=int, default=20)
    ap.add_argument("--ngen", type=int, default=48)
    ap.add_argument("--sample", action="store_true",
                    help="sample instead of greedy (default greedy)")
    ap.add_argument("--debug", action="store_true")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    DEBUG[0] = args.debug
    exclude = None
    if args.exclude_names:
        with open(args.exclude_names) as f:
            exclude = {ln.strip() for ln in f if ln.strip()}
        print("excluded training names", len(exclude), flush=True)
    rows = build_rows(args.names, exclude=exclude)
    print("device", dev, "names", [r["name"] for r in rows], flush=True)
    model, ubm, ck = load(args.ckpt, args.vocab, dev)
    report = {"excluded": bool(exclude), "ckpt": args.ckpt,
              "greedy": not args.sample, "tbases": args.tbases,
              "rows": [{k: r[k] for k in ("name", "other", "animal")}
                       for r in rows], "cells": {}}
    for same in (True, False):
        key = "same" if same else "swap"
        for k in (0, 1, 2):
            s = score(model, ubm, rows, dev, k, same, args.ngen,
                      args.tbases, not args.sample)
            report["cells"].setdefault(key, {})[str(k)] = s
            print(f"  {key} prime={k}  {s['hit']:2d}/{s['n']}"
                  f" = {s['rate']:.2f}  echo {s['echo_rate']:.2f}", flush=True)
            for r in s["rows"][:2]:
                print(f"    {r['name']:9s} hit={int(r['hit'])}"
                      f"  {r['out'][:60]!r}", flush=True)
    if args.out:
        with open(args.out, "w") as f:
            json.dump(report, f, indent=1)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
