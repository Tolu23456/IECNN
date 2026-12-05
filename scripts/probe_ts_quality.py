"""Held-out generation probe for the TinyStories checkpoint.

Twenty unseen openings from the official validation split, the same prompts and
seed for both decoders (greedy and top-k40/T0.7), and two questions the single
sample cannot answer:

  * RETENTION: do the names/places introduced in the prompt survive into the
    continuation, or does the model drift to a new cast?
  * DIVERSITY: are twenty different prompts producing twenty different
    continuations, or the same generic story with different nouns?

The prompt is the first two sentences of each story (bounded to 200 bytes), so
it ends at a natural boundary instead of mid-word. Stories are sampled evenly
across the validation file, not taken from its first page.

Usage:
  PYTHONPATH=. python3 scripts/probe_ts_quality.py \
      --ckpt /kaggle/input/.../ckpt/....pt --val /kaggle/input/.../ts_val.txt
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
import urllib.request

import torch

from models.generate import generate_bytes
from models.iecnn import build_iecnn

V = 256
CTX = 256
NPROMPT = int(os.environ.get("TSQ_PROMPTS", "20"))
NGEN = int(os.environ.get("TSQ_BYTES", "192"))
PROMPT_BYTES = int(os.environ.get("TSQ_PROMPT_BYTES", "200"))
TEMP = float(os.environ.get("TSQ_TEMP", "0.7"))
TOPK = int(os.environ.get("TSQ_TOPK", "40"))
HF_VALID = ("https://huggingface.co/datasets/roneneldan/TinyStories/"
            "resolve/main/TinyStories-valid.txt")

# Capitalised words that are grammar, not entities. A prompt whose only
# capitalised tokens are in this set is skipped rather than scored as a
# vacuous 1.0.
STOP = {
    "The", "A", "An", "Once", "One", "After", "Then", "When", "But", "And",
    "She", "He", "It", "They", "This", "That", "There", "His", "Her", "Their",
    "As", "At", "In", "On", "For", "With", "So", "Now", "Later", "Soon",
    "Every", "Little", "Big", "Today", "Tomorrow", "First", "Finally", "But",
    "However", "Meanwhile", "Suddenly", "One", "Two", "Three", "Yes", "No",
    "Oh", "Wow", "Look", "Come", "Let", "Lets", "Do", "Did", "Was", "Were",
    "Is", "Are", "Can", "Could", "Will", "Would", "Should", "Have", "Has",
    "Had", "What", "Why", "How", "Who", "Where", "Which", "If", "Because",
    "While", "Before", "Under", "Over", "Into", "Out", "Up", "Down", "Not",
}


def find_input(pattern: str):
    hits = []
    for root in ("/kaggle/input", "/kaggle/working", "."):
        hits.extend(glob.glob(os.path.join(root, "**", pattern), recursive=True))
    return sorted(set(hits))


def load_val(path: str | None) -> bytes:
    if path and os.path.exists(path):
        return open(path, "rb").read()
    hits = find_input("ts_val.txt")
    if hits:
        return open(hits[0], "rb").read()
    dst = "/kaggle/working/ts_val.txt"
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    print(f"downloading {HF_VALID}", flush=True)
    urllib.request.urlretrieve(HF_VALID, dst)
    return open(dst, "rb").read()


def stories(raw: bytes) -> list[str]:
    out = []
    for part in raw.split(b"<|endoftext|>"):
        s = part.decode("utf-8", "replace").strip()
        if len(s) >= 400:
            out.append(s)
    return out


def prompt_of(story: str, cap: int) -> str:
    """Whole sentences up to `cap` bytes, ending at punctuation."""
    sents = re.split(r"(?<=[.!?])\s+", story)
    p = ""
    for s in sents[:4]:
        cand = (p + " " + s).strip()
        if len(cand.encode()) > cap:
            break
        p = cand
    return p[:cap]


def entities(prompt: str) -> list[str]:
    seen = []
    for w in re.findall(r"\b[A-Z][a-z]{1,}\b", prompt):
        if w in STOP or w in seen:
            continue
        seen.append(w)
    return seen


def lcs_len(a: bytes, b: bytes) -> int:
    if len(a) < len(b):
        a, b = b, a
    prev = [0] * (len(b) + 1)
    for x in a:
        cur = [0]
        for j, y in enumerate(b, 1):
            if x == y:
                cur.append(prev[j - 1] + 1)
            else:
                cur.append(max(prev[j], cur[-1]))
        prev = cur
    return prev[-1]


def diversity(samples: list[bytes]) -> dict:
    if len(samples) < 2:
        return {"pair_mean_lcs": 0.0, "diversity": 1.0, "collapse_rate": 0.0}
    vals = []
    for i in range(len(samples)):
        for j in range(i + 1, len(samples)):
            vals.append(lcs_len(samples[i], samples[j]))
    mean_lcs = sum(vals) / len(vals)
    mean_len = sum(len(s) for s in samples) / len(samples)
    return {"pair_mean_lcs": round(mean_lcs, 2),
            "diversity": round(1.0 - mean_lcs / max(mean_len, 1.0), 4),
            "collapse_rate": round(sum(v >= 64 for v in vals) / len(vals), 4)}


def distinct(samples: list[bytes], n: int) -> float:
    grams = set()
    total = 0
    for s in samples:
        for i in range(max(0, len(s) - n + 1)):
            grams.add(s[i:i + n])
            total += 1
    return round(len(grams) / max(total, 1), 4)


def _has_word(y: bytes, e: str) -> bool:
    return re.search(rb"(?<![A-Za-z])" + re.escape(e.encode())
                     + rb"(?![A-Za-z])", y) is not None


def run_mode(model, prompts: list[bytes], mode: str, gen_bytes: int) -> dict:
    outs, retained, lenient, total_ent, rows = [], 0, 0, 0, []
    for i, p in enumerate(prompts):
        x = torch.tensor(list(p), dtype=torch.long, device="cuda").unsqueeze(0)
        y = generate_bytes(model, x, gen_bytes, mode=mode, temp=TEMP, topk=TOPK,
                           ctx=CTX, seed=1234 + i)
        outs.append(y)
        ents = entities(p.decode("utf-8", "replace"))
        hit = [e for e in ents if _has_word(y, e)]
        loose = [e for e in ents if e.encode() in y]
        retained += len(hit)
        lenient += len(loose)
        total_ent += len(ents)
        rows.append({"i": i, "prompt": p.decode("utf-8", "replace"),
                     "out": y.decode("utf-8", "replace"),
                     "entities": ents, "retained": hit, "lenient": loose})
    return {"retention": round(retained / max(total_ent, 1), 4),
            "retained": retained, "lenient": round(lenient / max(total_ent, 1), 4),
            "entities": total_ent,
            "eot_rate": round(sum(b"<|endoftext|>" in o for o in outs)
                              / max(len(outs), 1), 4),
            **diversity(outs),
            "distinct_1": distinct(outs, 1),
            "distinct_2": distinct(outs, 2),
            "distinct_3": distinct(outs, 3),
            "rows": rows}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="")
    ap.add_argument("--val", default="")
    ap.add_argument("--settings", default=os.environ.get(
        "TSQ_SETTINGS", "in-context:96:128,long:200:192"))
    args = ap.parse_args()

    if not torch.cuda.is_available():
        raise SystemExit("CUDA is not available")
    dev = torch.device("cuda")
    print("GPU", torch.cuda.get_device_name(0), flush=True)

    ck_path = args.ckpt
    if not ck_path:
        hits = find_input("ckpt/*.pt") + find_input("*.pt")
        hits = [h for h in hits if "tinystories" in h.lower()
                or "sc3ev" in os.path.basename(h)]
        if not hits:
            raise SystemExit("no checkpoint found")
        ck_path = hits[0]
    print("ckpt", ck_path, flush=True)
    ck = torch.load(ck_path, map_location="cpu", weights_only=False)
    cfg = ck["cfg"]
    model = build_iecnn(cfg, V).to(dev)
    model.load_state_dict(ck["state_dict"])
    model.eval()
    print("params", sum(p.numel() for p in model.parameters()), flush=True)

    raw = load_val(args.val)
    ss = stories(raw)
    print("stories", len(ss), flush=True)
    # evenly spaced, deterministic, and never the first story used in training
    idx = [int(round(i * (len(ss) - 1) / max(NPROMPT - 1, 1)))
           for i in range(NPROMPT)]
    out = {"ckpt": ck_path, "n_prompts": len(prompts := []), "settings": {}}
    for spec in args.settings.split(","):
        name, pbytes, gbytes = spec.split(":")
        pbytes, gbytes = int(pbytes), int(gbytes)
        prompts = []
        for i in idx:
            p = prompt_of(ss[i], pbytes).encode("utf-8")[:CTX]
            if len(p) >= 40 and entities(p.decode("utf-8", "replace")):
                prompts.append(p)
        print(f"setting {name} prompt<={pbytes} gen={gbytes} "
              f"scored {len(prompts)}", flush=True)
        out["n_prompts"] = max(out["n_prompts"], len(prompts))
        out["settings"][name] = {
            "prompt_bytes": pbytes, "gen_bytes": gbytes,
            "n": len(prompts),
            "greedy": run_mode(model, prompts, "greedy", gbytes),
            "sample": run_mode(model, prompts, "sample", gbytes),
        }
    print("TSQ " + json.dumps(out), flush=True)
    with open("/kaggle/working/ts_probe.json", "w") as f:
        json.dump(out, f, indent=1)
    for name, setting in out["settings"].items():
        for mode in ("greedy", "sample"):
            r = setting[mode]
            print(f"\n=== {name}/{mode} retention {r['retention']} "
                  f"({r['retained']}/{r['entities']}) lenient {r['lenient']} "
                  f"diversity {r['diversity']} collapse {r['collapse_rate']} "
                  f"eot {r['eot_rate']}", flush=True)
            for row in r["rows"]:
                print(f"--- {name}/p{row['i']} ents={row['entities']} "
                      f"kept={row['retained']}", flush=True)
                print("PROMPT", row["prompt"].replace("\n", " ")[:220], flush=True)
                print("OUT   ", row["out"].replace("\n", " ")[:260], flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
