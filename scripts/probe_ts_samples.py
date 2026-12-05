"""Show held-out generations for one or more checkpoints side by side.

Same prompts, same seed, greedy and top-k40/T0.7, so the only difference is the
weights. Prints retention/diversity plus every PROMPT/OUT pair so the quality
change is visible, not just a number.

Usage:
  PYTHONPATH=. python3 scripts/probe_ts_samples.py \
      base.pt names3.pt names6.pt --val ts_val.txt --prompts 10 --bytes 128
"""
from __future__ import annotations

import argparse
import json
import os

import torch

from models.generate import generate_bytes
from models.iecnn import build_iecnn
from scripts.probe_ts_quality import (entities, prompt_of, stories, _has_word,
                                      diversity)

V = 256
CTX = 256
TEMP = 0.7
TOPK = 40


def load(path: str, device):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    model = build_iecnn(ck["cfg"], V).to(device)
    model.load_state_dict(ck["state_dict"])
    model.eval()
    return model, ck


@torch.no_grad()
def gen_all(model, prompts, n, mode, device):
    outs = []
    for i, p in enumerate(prompts):
        x = torch.tensor(list(p), dtype=torch.long,
                         device=device).unsqueeze(0)
        y = generate_bytes(model, x, n, mode=mode, temp=TEMP, topk=TOPK,
                           ctx=CTX, seed=1234 + i)
        outs.append(y)
    return outs


def pick_prompts(val_raw: bytes, n: int):
    ss = stories(val_raw)
    idx = [int(round(i * (len(ss) - 1) / max(n - 1, 1))) for i in range(n)]
    prompts, casts = [], []
    for i in idx:
        p = prompt_of(ss[i], 96).encode("utf-8")[:CTX]
        if len(p) < 40:
            continue
        prompts.append(p)
        casts.append(entities(p.decode("utf-8", "replace")))
    return prompts, casts


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpts", nargs="+")
    ap.add_argument("--val", required=True)
    ap.add_argument("--prompts", type=int, default=10)
    ap.add_argument("--bytes", type=int, default=128)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device", device, flush=True)
    val_raw = open(args.val, "rb").read()
    prompts, casts = pick_prompts(val_raw, args.prompts)
    total = sum(len(c) for c in casts)
    print(f"prompts {len(prompts)} entities {total}", flush=True)

    report = {"prompts": [p.decode("utf-8", "replace") for p in prompts],
              "casts": casts, "checkpoints": {}}
    for path in args.ckpts:
        model, ck = load(path, device)
        name = os.path.basename(path)
        n_dots = ck["cfg"]["model"].get("n_dots")
        block = {"n_dots": n_dots, "modes": {}}
        for mode in ("greedy", "sample"):
            outs = gen_all(model, prompts, args.bytes, mode, device)
            kept = sum(sum(_has_word(y, e) for e in es)
                       for y, es in zip(outs, casts))
            div = diversity(outs)
            print(f"\n=== {name}  dots {n_dots}  {mode}  retention "
                  f"{kept}/{total} = {kept / max(total, 1):.3f}  "
                  f"diversity {div['diversity']} collapse "
                  f"{div['collapse_rate']}", flush=True)
            rows = []
            for p, y, es in zip(prompts, outs, casts):
                hit = [e for e in es if _has_word(y, e)]
                pt = p.decode("utf-8", "replace").replace("\n", " ")
                ot = y.decode("utf-8", "replace").replace("\n", " ")
                print(f"--- ents={es} kept={hit}", flush=True)
                print("PROMPT", pt[:200], flush=True)
                print("OUT   ", ot[:260], flush=True)
                rows.append({"prompt": pt, "out": ot, "entities": es,
                             "retained": hit})
            block["modes"][mode] = {"retained": kept, "entities": total,
                                    "retention": kept / max(total, 1),
                                    **div, "rows": rows}
        report["checkpoints"][name] = block

    if args.out:
        with open(args.out, "w") as f:
            json.dump(report, f, indent=1)
        print("wrote", args.out, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
