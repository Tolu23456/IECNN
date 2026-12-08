"""Teach the copy circuit with UNBOUNDED novel names.

The first name fine-tune used a fixed 80-name list. The generalization probe
showed why that fails: on unseen names the model scores 0.00 and substitutes the
nearest list entry (Zephyr -> Zorp, Quorra -> Quill). Memorising the list is a
valid way to lower the training loss, so copying is never forced.

This trainer fixes the data, not the architecture. Every story gets freshly
generated, pronounceable names from a huge space; each name is used once in the
corpus and repeated 3-6 times inside its story. Under that data the only way to
lower the loss is to copy the name from the context, which is exactly the skill
the retained-prompt probe measures.

Held-out evaluation names come from a disjoint seed and are never trained on, so
the in-run metric is the same test as `probe_ts_generalize.py` sets B/C/D.

Usage:
  PYTHONPATH=. python3 scripts/finetune_ts_copyname.py \
      --ckpt base.pt --train ts_train.txt --val ts_val.txt \
      --minutes 60 --out /kaggle/working/copy
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import time

import torch
import torch.nn.functional as F

from models.generate import generate_bytes
from models.iecnn import build_iecnn
from scripts.name_weights import mark_name_weights, weight_index
from scripts.finetune_ts_names import (ADJS, ANIMALS, OBJECTS, PLACES, SEP,
                                       TEMPLATES, VERBS, load_state, save,
                                       val_bpc)
from scripts.probe_ts_quality import _has_word, entities

V = 256
T = 256
B = 32


def name_weight_batch(wts, starts, t, device, dtype):
    """(B, t) loss weights gathered from the CPU weight table.

    PyTorch requires advanced indices to be on the indexed tensor's device (or
    CPU), so building the index with `device=dev` makes the very first CUDA step
    raise "indices should be either on cpu or on the same device".  The table is
    one byte per corpus byte and lives on CPU; only the gathered batch moves.
    """
    wi = torch.tensor(weight_index(starts, t), dtype=torch.long)
    return wts[wi].to(device=device, dtype=dtype)

ONSETS = ["b", "br", "c", "ch", "d", "dr", "f", "fl", "g", "gr", "h", "j",
          "k", "kr", "l", "m", "n", "p", "pl", "qu", "r", "s", "sh", "sk",
          "sl", "st", "t", "th", "tr", "v", "w", "y", "z", "zr"]
VOWELS = ["a", "e", "i", "o", "u", "ai", "ea", "ee", "oa", "ou", "ie"]
CODAS = ["", "b", "ck", "d", "f", "g", "k", "l", "m", "n", "nd", "ng", "p",
         "r", "s", "sh", "st", "t", "th", "v", "x", "z"]

# Names/words whose prior we do NOT want to count as copying.
RESERVED = {
    "Lily", "Tim", "Tom", "Ben", "Sam", "Sara", "Sarah", "Lucy", "Jack",
    "Max", "Mia", "Anna", "Emma", "Leo", "Oliver", "Sophie", "Chloe", "Noah",
    "Ava", "Ella", "James", "Grace", "Henry", "Ruby", "Oscar", "Daisy",
    "Finn", "Maya", "Nora", "Iris", "Milo", "Hazel", "Jonah", "Piper",
    "Rowan", "Thea", "Felix", "Wren", "Zorp", "Vexa", "Quill", "Nix",
    "Jorya", "Pell", "Miro", "Tas", "Vey", "Anouk", "Sable", "Orin",
    "Kestrel", "Luma", "Brin", "Cael", "Dara", "Eira", "Fenn", "Gale",
    "Hala", "Ivo", "Jora", "Kael", "Lior", "Mira", "Neri", "Orla", "Pax",
    "Rhea", "Sol", "Tavi", "Ula", "Vero", "Wynn", "Xan", "Yara", "Zeta",
    "Once", "The", "One", "Every", "There", "Then", "When", "After",
}


def make_name(rng: random.Random) -> str:
    for _ in range(200):
        syl = rng.choice([2, 2, 2, 3])
        s = ""
        for i in range(syl):
            s += rng.choice(ONSETS) + rng.choice(VOWELS)
            if i < syl - 1 or rng.random() < 0.35:
                s += rng.choice(CODAS)
        s = s[:8]
        if 4 <= len(s) <= 8:
            s = s[0].upper() + s[1:]
            if s not in RESERVED:
                return s
    return "Zephyr"


# Name-initial openings the ten templates never produce. These exist so that a
# sentence like "Zephyr opened the rusty gate..." is IN distribution: without
# them the model treats any unfamiliar opening as a story boundary and emits
# <|endoftext|> instead of continuing (the C-set failure in the first run).
OPENINGS = [
    "{a} found a shiny {obj} beside the {place}.",
    "{a} saw a tiny {animal} hiding under the {obj}.",
    "{a} opened the old wooden gate and looked inside.",
    "{a} counted the bright stars above the {place}.",
    "{a} traded a {obj} for a jar of honey at the {place}.",
    "{a} carried a heavy basket all the way to the {place}.",
    "{a} heard a strange sound coming from the {place}.",
    "{a} painted a picture of a {adj} {animal}.",
    "{a} built a small boat out of an old {obj}.",
    "{a} chased a butterfly across the {place}.",
    "{a} hid behind a {adj} bush near the {place}.",
    "{a} dropped the {obj} and started to cry.",
    "{a} laughed at the funny {animal} in the {place}.",
    "{a} waved goodbye and walked toward the {place}.",
    "{a} picked up the {obj} and put it in a bag.",
    "{a} climbed the tallest tree in the {place}.",
    "{a} woke up early and looked out the window.",
    "{a} baked a {adj} cake for the whole family.",
    "{a} cleaned the muddy boots by the door.",
    "{a} followed a trail of {obj}s into the woods.",
    "{a} sat on a rock and watched the clouds.",
    "{a} knocked on the door of the little house.",
    "{a} whispered a secret to the {animal}.",
    "{a} jumped over the puddle and kept running.",
    "{a} drew a map of the {place} on a napkin.",
    "{a} wore a {adj} hat to the {place}.",
    "{a} shared a {obj} with a hungry {animal}.",
    "{a} turned the corner and stopped in surprise.",
    "{a} sang a quiet song while walking home.",
    "{a} dug a deep hole in the soft dirt.",
    "{a} waited by the gate for a long time.",
    "{a} polished the old {obj} until it shone.",
    "{a} gathered red berries in a small cup.",
    "{a} floated a paper boat down the stream.",
    "{a} told a story about a brave {animal}.",
    "{a} forgot where the {obj} was hidden.",
]


def build_corpus_novel(out_path: str, n_stories: int, replay_bytes: int,
                       train_path: str, seed: int = 11,
                       drill: float = 0.3, diverse: bool = False,
                       weight_path: str | None = None,
                       name_weight: int = 1,
                       name_offsets=(0, 1)) -> dict:
    rng = random.Random(seed)
    used = set()
    drills = 0
    openings_n = 0
    weights = bytearray()

    def fresh() -> str:
        while True:
            n = make_name(rng)
            if n not in used:
                used.add(n)
                return n

    with open(out_path, "wb") as f:
        for _ in range(n_stories):
            a, b, c = fresh(), fresh(), fresh()
            t = rng.choice(TEMPLATES)
            s = t.format(
                a=a, b=b, c=c,
                animal=rng.choice(ANIMALS), place=rng.choice(PLACES),
                place2=rng.choice(PLACES), obj=rng.choice(OBJECTS),
                obj2=rng.choice(OBJECTS), verb=rng.choice(VERBS),
                verb2=rng.choice(VERBS), adj=rng.choice(ADJS))
            if diverse and rng.random() < 0.8:
                # A name-initial opening the templates never produce. Without
                # this the model only ever sees ten story starts, so a prompt
                # like "Zephyr opened the rusty gate..." is out of distribution
                # and it answers with <|endoftext|> instead of continuing.
                o = rng.choice(OPENINGS).format(
                    a=a, b=b,
                    animal=rng.choice(ANIMALS), place=rng.choice(PLACES),
                    obj=rng.choice(OBJECTS), verb=rng.choice(VERBS),
                    adj=rng.choice(ADJS))
                s = o + " " + s
                openings_n += 1
            if rng.random() < drill:
                s = f"{a} said hello. {a} smiled. {b} waved. " + s
                drills += 1
            f.write(s.encode("utf-8") + SEP)
            if weight_path is not None:
                weights.extend(mark_name_weights(
                    s, (a, b, c), name_weight, name_offsets))
                weights.extend(b"\x01" * len(SEP))
        if replay_bytes > 0:
            with open(train_path, "rb") as rf:
                left = int(replay_bytes)
                while left > 0:
                    b = rf.read(min(left, 1 << 22))
                    if not b:
                        break
                    f.write(b)
                    if weight_path is not None:
                        weights.extend(b"\x01" * len(b))
                    left -= len(b)
    if weight_path is not None:
        with open(weight_path, "wb") as wf:
            wf.write(weights)
    # The held-out probe must be able to remove any name this run trained on.
    with open(os.path.join(os.path.dirname(out_path), "used_names.txt"),
              "w") as nf:
        for n in sorted(used):
            nf.write(n + "\n")
    return {"bytes": os.path.getsize(out_path), "names": len(used),
            "drills": drills, "openings": openings_n, "used": used,
            "weight_bytes": len(weights)}


def novel_names(seed: int = 9001, k: int = 24,
                exclude: set | None = None) -> list[str]:
    """`k` names that never occur in the corpus built with `exclude=None`'s
    generator stream. Deterministic for a given seed."""
    rng = random.Random(seed)
    names, seen = [], set(RESERVED)
    while len(names) < k:
        n = make_name(rng)
        if n not in seen and (exclude is None or n not in exclude):
            seen.add(n)
            names.append(n)
    return names


def filter_probe_sets(sets: dict, exclude: set | None) -> dict:
    """Drop any prompt that names an excluded entity.

    The generated names are excluded upstream, but the fixed G/H prompts name
    specific entities by design.  If a corpus ever contained one of them, the
    probe would score a trained name as novel; dropping the prompt is the
    honest failure mode.
    """
    if not exclude:
        return sets
    return {k: [p for p in v if not any(e in exclude for e in entities(p))]
            for k, v in sets.items()}


def heldout_sets(seed: int = 9001, exclude: set | None = None) -> dict:
    """Fixed novel names in the exact probe formats.

    `exclude` is the set of names in the training corpus. Two independent RNG
    streams can still collide by chance (the name space is finite), and one
    collision would let the model recall instead of copy, so they are removed
    rather than assumed absent.
    """
    names = novel_names(seed, 24, exclude)
    a, b, c, d, e, f, g, h = names[:8]
    sets = {
        "B_novel_names": [
            f"Once upon a time, there was a happy rabbit named {a}. {a} lived near the park. {a} loved to run.",
            f"{b} was a little bear. Every morning, {b} walked to the forest. {b} liked to play with {c}.",
            f"One sunny day, {d} and {e} went to the beach. {d} wanted to swim, but {e} wanted to dig.",
            f"There was a kind turtle called {f}. {f} had a friend named {g}. {f} and {g} lived in a pond.",
        ],
        "C_novel_frames": [
            f"{names[8]} found a tiny penguin behind the barn and decided to keep it warm.",
            f"{names[9]} opened the rusty gate and saw a garden full of sleepy bees.",
            f"{names[10]} traded his last coin for a jar of glowing seeds at the market.",
            f"{names[11]} counted the stars above the harbor and named one after her brother.",
        ],
        "D_distractors": [
            f"Once upon a time, a girl named {names[12]} had a red kite. Her friend {names[13]} had a blue ball. They met {names[14]}, who had a green hat. The children played until lunch. Then {names[12]}",
            f"A boy named {names[15]} found a small frog. His sister {names[16]} found a snail. Their mother {names[17]} called them for dinner. After dinner, {names[15]}",
        ],
        "E_gender": [
            f"Once upon a time, there was a boy named {names[18]}. {names[18]}",
            f"Once upon a time, there was a girl named {names[19]}. {names[19]}",
        ],
        "F_multi_entity": [
            f"{names[20]} gave {names[21]} a red ball. {names[21]} gave {names[20]} a blue kite. Then {names[20]}",
            f"{names[22]} and {names[23]} built a sandcastle. {names[22]} added a tower. {names[23]} added a moat. Then",
        ],
        # Names outside the generator's phonotactics. If the model copies
        # BYTES these are no harder than any other name; if it uses a name
        # prior or a learned "name shape" these break.
        "G_hard_names": [
            "Once upon a time, there was a little fox named Xiomara. Xiomara lived near the river. Xiomara loved to run.",
            "Thaddeus was a kind bear. Every morning, Thaddeus walked to the forest. Thaddeus liked to play with Ngozi.",
            "One sunny day, Krzysztof and Aoife went to the beach. Krzysztof wanted to swim, but Aoife wanted to dig.",
            "There was a brave turtle called Solveig. Solveig had a friend named Rhys. Solveig and Rhys lived in a pond.",
        ],
    }
    return filter_probe_sets(sets, exclude)


# Direct "say the name again" test: the only correct behaviour is a byte copy.
# Targets are explicit so punctuation/capitalised words cannot pollute the score.
H_REPEAT = {
    "The name is Xiomara. Say it again: ": "Xiomara",
    "The name is Thaddeus. Say it again: ": "Thaddeus",
    "The name is Ngozi. Say it again: ": "Ngozi",
    "The name is Solveig. Say it again: ": "Solveig",
}
SETS_H = {"H_repeat": list(H_REPEAT)}


@torch.no_grad()
def gen(model, prompt: str, n: int, device) -> bytes:
    p = prompt.encode("utf-8")[:T]
    x = torch.tensor(list(p), dtype=torch.long, device=device).unsqueeze(0)
    return generate_bytes(model, x, n, mode="greedy", ctx=T, seed=1234)


def score_sets(model, sets: dict, device, n: int = 96) -> dict:
    out = {}
    for name, prompts in sets.items():
        kept = tot = subs = 0
        msum = 0
        for p in prompts:
            y = gen(model, p, n, device)
            text = y.decode("utf-8", "replace")
            ents = ([H_REPEAT[p]] if name == "H_repeat" else entities(p))
            hit = [e for e in ents if _has_word(y, e)]
            kept += len(hit)
            tot += len(ents)
            msum += sum(text.count(e) for e in ents)
        out[name] = {"retention": kept / max(tot, 1), "kept": kept,
                     "entities": tot, "mentions": msum}
    bc = [out[k] for k in ("B_novel_names", "C_novel_frames") if k in out]
    out["novel_bc"] = {
        "retention": (sum(x["kept"] for x in bc)
                      / max(sum(x["entities"] for x in bc), 1)),
        "kept": sum(x["kept"] for x in bc),
        "entities": sum(x["entities"] for x in bc),
    }
    return out


@torch.no_grad()
def natural_retention(model, val_raw: bytes, device, n_prompt: int = 16,
                      n: int = 96) -> float:
    from scripts.probe_ts_quality import prompt_of, stories
    ss = stories(val_raw)
    idx = [int(round(i * (len(ss) - 1) / max(n_prompt - 1, 1)))
           for i in range(n_prompt)]
    kept = tot = 0
    for i in idx:
        p = prompt_of(ss[i], 96).encode("utf-8")[:T]
        ents = entities(p.decode("utf-8", "replace"))
        if len(p) < 40 or not ents:
            continue
        y = gen(model, p.decode("utf-8", "replace"), n, device)
        kept += sum(1 for e in ents if _has_word(y, e))
        tot += len(ents)
    return kept / max(tot, 1)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--train", required=True)
    ap.add_argument("--val", required=True)
    ap.add_argument("--minutes", type=float, default=60)
    ap.add_argument("--out", default="/kaggle/working/copy")
    ap.add_argument("--stories", type=int, default=250_000)
    ap.add_argument("--replay-mb", type=int, default=80)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--drill", type=float, default=0.3)
    ap.add_argument("--diverse", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    # Upweight the first two bytes of every name occurrence.  The recall probe
    # says the gap is exactly initiation (0/20 at k=0, 17/20 at k=2), and the
    # labels are free because each name repeats 3-6 times per story.
    ap.add_argument("--name-weight", type=int, default=1)
    ap.add_argument("--name-offsets", default="0,1")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device", dev, flush=True)
    model, cfg, _ = load_state(args.ckpt, dev)
    print("loaded", sum(p.numel() for p in model.parameters()), "params",
          "dots", cfg["model"]["n_dots"], flush=True)

    n_stories = 200 if args.smoke else args.stories
    data_path = os.path.join(args.out, "copy_corpus.bin")
    weight_path = (os.path.join(args.out, "copy_weights.bin")
                   if args.name_weight > 1 else None)
    offsets = tuple(int(v) for v in args.name_offsets.split(",") if v)
    info = build_corpus_novel(data_path, n_stories,
                              (0 if args.smoke else args.replay_mb << 20),
                              args.train, drill=args.drill,
                              diverse=args.diverse,
                              weight_path=weight_path,
                              name_weight=args.name_weight,
                              name_offsets=offsets)
    print("corpus", {k: v for k, v in info.items() if k != "used"}, flush=True)
    raw = open(data_path, "rb").read()
    train = torch.frombuffer(raw, dtype=torch.uint8)
    wts = None
    if weight_path is not None:
        wr = open(weight_path, "rb").read()
        if len(wr) != len(raw):
            raise SystemExit("weight/corpus length mismatch")
        wts = torch.frombuffer(wr, dtype=torch.uint8)
    print("sample:", raw[:400].decode("utf-8", "replace").replace("\n", " "),
          flush=True)
    val_raw = open(args.val, "rb").read()
    val = torch.frombuffer(val_raw, dtype=torch.uint8)

    sets = heldout_sets(exclude=info["used"])
    sets.update(filter_probe_sets(SETS_H, info["used"]))
    print("heldout", {k: len(v) for k, v in sets.items()}, flush=True)
    print("heldout names", json.dumps(
        sorted({e for v in sets.values() for p in v
                for e in ([H_REPEAT[p]] if p in H_REPEAT else entities(p))})),
        flush=True)
    base_sets = score_sets(model, sets, dev)
    base_nat = natural_retention(model, val_raw, dev)
    base_bpc = val_bpc(model, val, dev)
    print("start novel", json.dumps(base_sets), flush=True)
    print("start natural retention", round(base_nat, 4),
          "bpc", round(base_bpc, 4), flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr,
                            betas=(0.9, 0.95), weight_decay=0.01)
    g = torch.Generator().manual_seed(123)
    span = train.numel() - T - 1
    t0 = time.time()
    deadline = t0 + (0.02 if args.smoke else args.minutes * 60)
    step = 0
    next_eval = t0
    best = -1.0
    best_tie = -1.0
    best_path = os.path.join(args.out, "best_copy.pt")
    last_path = os.path.join(args.out, "last_copy.pt")
    history = [{"step": 0, "sec": 0.0, "bpc": round(base_bpc, 4),
                "B": round(base_sets["B_novel_names"]["retention"], 4),
                "C": round(base_sets["C_novel_frames"]["retention"], 4),
                "D": round(base_sets["D_distractors"]["retention"], 4),
                "E": round(base_sets["E_gender"]["retention"], 4),
                "F": round(base_sets["F_multi_entity"]["retention"], 4),
                "G": round(base_sets["G_hard_names"]["retention"], 4),
                "H": round(base_sets["H_repeat"]["retention"], 4),
                "natural": round(base_nat, 4)}]
    while time.time() < deadline:
        model.train()
        i = (torch.rand(B, generator=g) * span).long()
        x = torch.stack([train[j:j + T] for j in i]).to(dev).long()
        y = torch.stack([train[j + 1:j + 1 + T] for j in i]).to(dev).long()
        frac = min(1.0, (time.time() - t0) / max(deadline - t0, 1.0))
        cur_lr = args.lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * frac)))
        for grp in opt.param_groups:
            grp["lr"] = cur_lr
        out = model(x)
        logp = out["final_log_probs"]
        if wts is None:
            loss = F.cross_entropy(logp.reshape(-1, V), y.reshape(-1))
        else:
            nll = F.cross_entropy(logp.reshape(-1, V), y.reshape(-1),
                                  reduction="none").view(B, T)
            w = name_weight_batch(wts, i.tolist(), T, dev, nll.dtype)
            loss = (nll * w).sum() / w.sum().clamp_min(1.0)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        step += 1
        el = time.time()
        if el >= next_eval:
            bpc = val_bpc(model, val, dev)
            nov = score_sets(model, sets, dev)
            nat = natural_retention(model, val_raw, dev)
            model.train()
            rec = {"step": step, "sec": round(el - t0, 1),
                   "loss": round(loss.item(), 4), "bpc": round(bpc, 4),
                   "B": round(nov["B_novel_names"]["retention"], 4),
                   "C": round(nov["C_novel_frames"]["retention"], 4),
                   "D": round(nov["D_distractors"]["retention"], 4),
                   "E": round(nov["E_gender"]["retention"], 4),
                   "F": round(nov["F_multi_entity"]["retention"], 4),
                   "G": round(nov["G_hard_names"]["retention"], 4),
                   "H": round(nov["H_repeat"]["retention"], 4),
                   "natural": round(nat, 4)}
            history.append(rec)
            print("EVAL " + json.dumps(rec), flush=True)
            # Primary selection is B: same frames, names never trained on.
            # Filling the slot there requires reading bytes from the prompt.
            b = nov["B_novel_names"]["retention"]
            tie = nov["C_novel_frames"]["retention"]
            if b > best or (b == best and tie > best_tie):
                best, best_tie = b, tie
                save(best_path, cfg, model, {"stage": "best_copy", **rec})
                print("SAVED BEST", best_path, flush=True)
            next_eval = el + (3 if args.smoke else 300)
        if step % 4000 == 0 and not args.smoke:
            save(last_path, cfg, model, {"stage": "last_copy", "step": step})
    save(last_path, cfg, model, {"stage": "last_copy", "step": step})
    # Show what the best checkpoint actually writes, so the morning report has
    # text and not only numbers.
    try:
        model.load_state_dict(torch.load(best_path, map_location=dev,
                                         weights_only=False)["state_dict"])
    except Exception as exc:  # pragma: no cover - defensive
        print("best reload failed", exc, flush=True)
    model.eval()
    samples = []
    for setn in ("B_novel_names", "C_novel_frames", "G_hard_names", "H_repeat"):
        for p in sets[setn][:2]:
            y = gen(model, p, 96, dev)
            ot = y.decode("utf-8", "replace").replace("\n", " ")
            print(f"SAMPLE {setn} IN  {p}", flush=True)
            print(f"SAMPLE {setn} OUT {ot}", flush=True)
            samples.append({"set": setn, "prompt": p, "out": ot})
    print("DONE", json.dumps({"steps": step, "best_B": best,
                              "history": history}), flush=True)
    with open(os.path.join(args.out, "summary.json"), "w") as f:
        json.dump({"best_B": best, "base": history[0],
                   "history": history, "samples": samples,
                   "corpus": {k: v for k, v in info.items()
                              if k != "used"}}, f, indent=1)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
