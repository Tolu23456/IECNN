"""Generalization probe for the name fine-tune.

The samples from `probe_ts_samples.py` show the fine-tune learned the synthetic
template ("X lived near the playground. Y loved to dance..."). That makes the
natural-prompt retention number ambiguous: is the model COPYING an arbitrary
name, or filling a name slot from a small memorized prior?

This probe separates those by holding out the two things a template filler
relies on:

  A  in-template, TRAINED names      (upper bound, contaminated by name prior)
  B  in-template, NOVEL names        (clean test of copying unseen names)
  C  NOVEL frames, novel names       (does binding survive outside the frames?)
  D  distractors + long-range        (track one entity among several)
  E  gender / pronoun                (boy->he, girl->she after the name)
  F  multi-entity swap               (two names, do they stay distinct?)

It also measures out-of-domain bpc (news, code, QA dialogue, prose) to see
whether the fine-tune forgot how to model anything but TinyStories.

Usage:
  PYTHONPATH=. python3 scripts/probe_ts_generalize.py \
      base.pt names3.pt names6.pt --val ts_val.txt --out gen.json
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re

import torch
import torch.nn.functional as F

from models.generate import generate_bytes
from models.iecnn import build_iecnn
from scripts.probe_ts_quality import entities, _has_word

V = 256
CTX = 256
TEMP = 0.7
TOPK = 40

SETS = {
    # A: trained frames + trained names. High retention here can be the name
    # PRIOR, not copying, because the model has seen every one of these names.
    "A_trained_names": [
        "Once upon a time, there was a happy rabbit named Lily. Lily lived near the park. Lily loved to run.",
        "Tom was a little bear. Every morning, Tom walked to the forest. Tom liked to play with Sam.",
        "One sunny day, Max and Mia went to the beach. Max wanted to swim, but Mia wanted to dig.",
        "There was a kind turtle called Ben. Ben had a friend named Anna. Ben and Anna lived in a pond.",
    ],
    # B: same frames, names that never appear in the fine-tune corpus.
    "B_novel_names": [
        "Once upon a time, there was a happy rabbit named Zephyr. Zephyr lived near the park. Zephyr loved to run.",
        "Quorra was a little bear. Every morning, Quorra walked to the forest. Quorra liked to play with Brint.",
        "One sunny day, Osric and Nalani went to the beach. Osric wanted to swim, but Nalani wanted to dig.",
        "There was a kind turtle called Tamsin. Tamsin had a friend named Kofi. Tamsin and Kofi lived in a pond.",
    ],
    # C: natural child-story frames the template generator never produced.
    "C_novel_frames": [
        "Zephyr found a tiny penguin behind the barn and decided to keep it warm.",
        "Quorra opened the rusty gate and saw a garden full of sleepy bees.",
        "Osric traded his last coin for a jar of glowing seeds at the market.",
        "Nalani counted the stars above the harbor and named one after her brother.",
    ],
    # D: the target name is introduced, then buried under other entities.
    "D_distractors": [
        "Once upon a time, a girl named Zephyr had a red kite. Her friend Quorra had a blue ball. They met Osric, who had a green hat. Nalani brought a yellow drum. The children played until lunch. Then Zephyr",
        "A boy named Brint found a small frog. His sister Tamsin found a snail. Their mother Kofi called them for dinner. After dinner, Brint",
        "Mirembe the duck lived by the pond. Dov the turtle lived under a rock. Xanthe the fox lived in the woods. One morning, Mirembe",
    ],
    # E: gender stated explicitly, then a continuation. Score pronouns.
    "E_gender": [
        "Once upon a time, there was a boy named Zephyr. Zephyr",
        "Once upon a time, there was a girl named Quorra. Quorra",
        "There was a man named Osric. Osric",
        "There was a woman named Nalani. Nalani",
    ],
    # F: two novel names interact; check both survive and are not swapped.
    "F_multi_entity": [
        "Zephyr gave Quorra a red ball. Quorra gave Zephyr a blue kite. Then Zephyr",
        "Osric and Nalani built a sandcastle. Osric added a tower. Nalani added a moat. Then",
        "Brint and Tamsin found a lost puppy. Brint fed the puppy. Tamsin brushed the puppy. Then",
    ],
}

GENDER = {
    "Once upon a time, there was a boy named Zephyr. Zephyr": "male",
    "Once upon a time, there was a girl named Quorra. Quorra": "female",
    "There was a man named Osric. Osric": "male",
    "There was a woman named Nalani. Nalani": "female",
}

# Names the checkpoint emits from its prior. Any of these that is NOT in the
# prompt, on a novel-name set, is a substitution (a fallback to the prior).
STOCK = {
    "Lily", "Timmy", "Ben", "Max", "Lucy", "Tom", "Sam", "Mia", "Anna",
    "Emma", "Jack", "Sarah", "Sara", "Ruby", "Mira", "Jora", "Miro",
    "Jonah", "Oscar", "Maya", "Nora", "Leo", "Iris", "Milo", "Hazel",
    "Sophie", "Chloe", "Noah", "Ava", "Ella", "James", "Grace", "Henry",
}

TEMPLATE_MARKERS = [
    "lived near the", "loved to", "One day,", "said, \"Hello",
    "went to the playground", "was very happy", "Every morning",
    "One sunny day", "liked to play", "lived in a pond", "had a friend named",
]

OOD = {
    "news": (
        "The city council approved a new budget on Tuesday, allocating funds "
        "for road repairs, public transit, and a pilot program that will place "
        "sensors in streetlights. Officials said the plan would be reviewed "
        "after six months. Residents can comment at the next public meeting, "
        "which is scheduled for the first Monday of the month. The mayor "
        "thanked the committee for its work and urged the public to attend. "
        "Opponents argued that the sensor program lacked a clear privacy "
        "policy and asked for a separate vote. The council agreed to publish "
        "the contracts online before any equipment is installed."
    ),
    "code": (
        "def solve(values, target):\n"
        "    seen = {}\n"
        "    for i, v in enumerate(values):\n"
        "        need = target - v\n"
        "        if need in seen:\n"
        "            return seen[need], i\n"
        "        seen[v] = i\n"
        "    return None\n\n"
        "def merge(left, right):\n"
        "    out = []\n"
        "    i = j = 0\n"
        "    while i < len(left) and j < len(right):\n"
        "        if left[i] <= right[j]:\n"
        "            out.append(left[i])\n"
        "            i += 1\n"
        "        else:\n"
        "            out.append(right[j])\n"
        "            j += 1\n"
        "    return out + left[i:] + right[j:]\n"
    ),
    "dialogue": (
        "Q: What is the capital of France?\nA: Paris.\n"
        "Q: Who wrote the novel Frankenstein?\nA: Mary Shelley.\n"
        "Q: What is the boiling point of water at sea level?\n"
        "A: One hundred degrees Celsius.\n"
        "Q: How many continents are there?\nA: Seven.\n"
        "Q: Which planet is closest to the sun?\nA: Mercury.\n"
        "Q: What is the largest ocean on Earth?\nA: The Pacific Ocean.\n"
        "Q: Who painted the Mona Lisa?\nA: Leonardo da Vinci.\n"
        "Q: What gas do plants absorb from the air?\nA: Carbon dioxide.\n"
    ),
    "prose": (
        "Rain writes its name on the window and erases it. The lamp leans over "
        "the table, tired of the same page. Outside, the street is a river of "
        "small lights, and every house keeps its own small weather. Morning "
        "will come with the sound of a kettle, and the night will fold itself "
        "away. In the hallway, a clock counts the seconds that nobody asked "
        "for. A cat sleeps on the warm radiator, dreaming of a field it has "
        "never seen. Somewhere a train pulls out of a station, carrying "
        "letters that will arrive too late."
    ),
}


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


@torch.no_grad()
def bpc_bytes(model, raw: bytes, device) -> float:
    x = torch.frombuffer(raw, dtype=torch.uint8).long()
    T = min(256, x.numel() - 2)
    if T < 32:
        return float("nan")
    tot, n = 0.0, 0
    for i in range(0, x.numel() - T - 1, T):
        a = x[i:i + T].unsqueeze(0).to(device)
        b = x[i + 1:i + 1 + T].unsqueeze(0).to(device)
        lp = model(a)["final_log_probs"].reshape(-1, V)
        tot += F.nll_loss(lp, b.reshape(-1), reduction="sum").item()
        n += b.numel()
    return tot / max(n, 1) / math.log(2)


def max_ngram_repeat(out: bytes, n: int = 16) -> int:
    counts = {}
    for i in range(max(0, len(out) - n + 1)):
        g = out[i:i + n]
        counts[g] = counts.get(g, 0) + 1
    return max(counts.values()) if counts else 0


def score_row(prompt: str, out: bytes) -> dict:
    ents = entities(prompt)
    text = out.decode("utf-8", "replace")
    hit = [e for e in ents if _has_word(out, e)]
    mentions = sum(len(re.findall(rb"(?<![A-Za-z])" + re.escape(e.encode())
                                 + rb"(?![A-Za-z])", out)) for e in ents)
    lower = text.lower()
    prompts_set = set(ents)
    stock_hits = sum(1 for s in STOCK if s not in prompts_set
                     and re.search(r"(?<![A-Za-z])" + s + r"(?![A-Za-z])", text))
    tpl = any(m.lower() in lower for m in TEMPLATE_MARKERS)
    rep = max_ngram_repeat(out)
    male = len(re.findall(r"\b(he|him|his)\b", lower))
    female = len(re.findall(r"\b(she|her|hers)\b", lower))
    return {
        "prompt": prompt, "out": text,
        "entities": ents, "retained": hit,
        "first_entity_kept": bool(ents) and ents[0] in hit,
        "mentions": mentions, "stock_subs": stock_hits,
        "template": tpl, "repeat16": rep, "loop": rep >= 3,
        "male": male, "female": female,
    }


def summarize(rows: list[dict]) -> dict:
    ents = sum(len(r["entities"]) for r in rows)
    kept = sum(len(r["retained"]) for r in rows)
    return {
        "prompts": len(rows),
        "entities": ents,
        "retention": kept / max(ents, 1),
        "mentions_per_prompt": sum(r["mentions"] for r in rows) / max(len(rows), 1),
        "first_entity_rate": sum(r["first_entity_kept"] for r in rows) / max(len(rows), 1),
        "stock_subs_per_prompt": sum(r["stock_subs"] for r in rows) / max(len(rows), 1),
        "template_rate": sum(r["template"] for r in rows) / max(len(rows), 1),
        "loop_rate": sum(r["loop"] for r in rows) / max(len(rows), 1),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpts", nargs="+")
    ap.add_argument("--val", default=None)
    ap.add_argument("--bytes", type=int, default=128)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device", device, flush=True)
    report = {"checkpoints": {}}

    for path in args.ckpts:
        model, ck = load(path, device)
        name = os.path.basename(path)
        block = {"n_dots": ck["cfg"]["model"].get("n_dots"),
                 "sets": {}, "ood_bpc": {}}
        print(f"\n##### {name}  dots {block['n_dots']}", flush=True)
        for set_name, prompts in SETS.items():
            rows = [score_row(p, gen(model, p, args.bytes, device))
                    for p in prompts]
            s = summarize(rows)
            if set_name == "E_gender":
                ok = 0
                for r in rows:
                    want = GENDER[r["prompt"]]
                    if want == "male" and r["male"] > r["female"]:
                        ok += 1
                    elif want == "female" and r["female"] > r["male"]:
                        ok += 1
                s["pronoun_match"] = ok / max(len(rows), 1)
            block["sets"][set_name] = {"summary": s, "rows": rows}
            print(f"  {set_name:18s} retention {s['retention']:.2f} "
                  f"first {s['first_entity_rate']:.2f} "
                  f"mentions {s['mentions_per_prompt']:.1f} "
                  f"stock_subs {s['stock_subs_per_prompt']:.1f} "
                  f"template {s['template_rate']:.2f} "
                  f"loop {s['loop_rate']:.2f}"
                  + (f" pronoun {s['pronoun_match']:.2f}"
                     if "pronoun_match" in s else ""), flush=True)
            for r in rows:
                print(f"    PROMPT {r['prompt'][:120]}", flush=True)
                print(f"    OUT    {r['out'][:200].replace(chr(10), ' ')}",
                      flush=True)
                print(f"    kept={r['retained']} subs={r['stock_subs']} "
                      f"tpl={r['template']} rep16={r['repeat16']}", flush=True)
        for tag, text in OOD.items():
            v = bpc_bytes(model, text.encode("utf-8"), device)
            block["ood_bpc"][tag] = v
            print(f"  OOD {tag:9s} {v:.4f} bpc", flush=True)
        if args.val:
            raw = open(args.val, "rb").read(1 << 20)
            v = bpc_bytes(model, raw, device)
            block["ood_bpc"]["tinystories_head"] = v
            print(f"  IN  tinystories {v:.4f} bpc", flush=True)
        report["checkpoints"][name] = block

    if args.out:
        with open(args.out, "w") as f:
            json.dump(report, f, indent=1)
        print("wrote", args.out, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
