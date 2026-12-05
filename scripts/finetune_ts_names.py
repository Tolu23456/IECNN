"""Name-binding fine-tune, then grow the dot population.

The 7 h TinyStories model writes fluent prose but keeps only ~1/3 of the
prompt's names even when they are inside the 256-byte window (and near chance
once they leave it). The per-dot audit says the three dots are healthy, so this
is a data problem: the model has a strong stock-name prior (Lily, Timmy, Ben)
and has never been asked to copy an arbitrary name consistently.

Phase 1 builds a 50/50 corpus of synthetic stories with a small cast whose
names repeat 3-6 times plus real TinyStories replay, then fine-tunes from the
checkpoint and evaluates the SAME natural retention probe every few minutes.
It saves the best-retention checkpoint, not just the last one, because natural
bpc will move very little while retention is the thing being taught.

Phase 2 grows the population 3 -> N by cloning each existing dot into the new
slots with a little noise, rebuilds the model at the larger dot count, and
continues from the best phase-1 checkpoint. Growing is only supported on the
dot axis; every changed tensor must differ on exactly one axis whose old/new
size is old_N/new_N. A tiny CPU self-test exercises the whole grow + forward
path before any GPU time is spent.

Usage:
  PYTHONPATH=. python3 scripts/finetune_ts_names.py \
      --ckpt ckpt.pt --train ts_train.txt --val ts_val.txt \
      --minutes 45 --grow-to 6 --grow-minutes 45 --out /kaggle/working/ft
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import random
import time

import torch
import torch.nn.functional as F

from models.generate import generate_bytes
from models.iecnn import build_iecnn
from scripts.probe_ts_quality import entities, prompt_of, stories, _has_word

V = 256
T = 256
B = 32
SEP = b"\n<|endoftext|>\n"

COMMON = """Lily Tim Tom Ben Sam Sara Sarah Lucy Jack Max Mia Anna Emma Leo
Oliver Sophie Chloe Noah Ava Ella James Grace Henry Ruby Oscar Daisy Finn
Maya Leo Nora Iris Milo Hazel Jonah Piper Rowan Thea Felix Wren""".split()
RARE = """Zorp Vexa Quill Nix Jorya Pell Miro Tas Vey Anouk Sable Orin Kestrel
Luma Brin Cael Dara Eira Fenn Gale Hala Ivo Jora Kael Lior Mira Neri Orla
Pax Rhea Sol Tavi Ula Vero Wynn Xan Yara Zeta""".split()
NAMES = COMMON + RARE

ANIMALS = "cat dog rabbit fox bear bird turtle mouse pony duck frog owl".split()
PLACES = ["park", "forest", "garden", "beach", "farm", "hill", "pond",
          "playground", "cave", "castle", "market", "river"]
OBJECTS = ["ball", "kite", "book", "box", "hat", "boat", "apple", "cookie",
           "flower", "shell", "stone", "pencil", "drum", "train"]
VERBS = ["play", "run", "jump", "sing", "draw", "build", "climb", "swim",
         "dance", "read", "paint", "dig"]
ADJS = ["happy", "little", "brave", "kind", "curious", "shy", "clever",
        "gentle", "busy", "merry", "quiet", "sunny"]

TEMPLATES = [
    'Once upon a time, there was a {adj} {animal} named {a}. {a} lived near the {place}. {a} loved to {verb}. One day, {a} met {b}. {b} said, "Hello, {a}!" {a} and {b} went to the {place2}. They found a {obj}. {a} gave the {obj} to {b}. {b} smiled and said, "Thank you, {a}!" {a} and {b} played all day.',
    '{a} was a {adj} {animal}. Every morning, {a} walked to the {place}. {a} liked to {verb} with {b}. One day, {b} brought a {obj} for {a}. {a} said, "This is for me, {b}?" {b} nodded. {a} and {b} shared the {obj} under a tree. {a} felt very happy.',
    'One sunny day, {a} and {b} went to the {place}. {a} wanted to {verb}, but {b} wanted to {verb2}. "Let us do both," said {a}. So {a} and {b} played together. {b} found a {obj} near the {place2}. {a} laughed and said, "Look, {b}, a {obj}!" They carried it home to show {c}. {c} was proud of {a} and {b}.',
    'There was a {adj} {animal} called {a}. {a} had a friend named {b}. {a} and {b} lived in a {place}. One day, {a} could not find {b}. {a} looked by the {place2} and behind a {obj}. At last, {a} heard {b} singing. {a} ran to {b} and said, "I found you, {b}!" {a} and {b} hugged and went home.',
    '{a} and {b} were best friends. They lived in a {place} with {c}. Every day, {a} and {b} helped {c} carry {obj}s. One morning, {c} asked {a} to {verb}. {a} was scared. {b} said, "Do not worry, {a}. I will help you." {a} and {b} did it together. {c} said, "Well done, {a} and {b}!"',
    'Once, a {adj} girl named {a} found a {obj} in the {place}. {a} showed it to {b}. {b} said, "What a lovely {obj}, {a}!" {a} and {b} took it to {c}. {c} told {a} and {b} a story about the {obj}. {a} listened and said, "Thank you, {c}." From that day, {a} kept the {obj} safe.',
    '{a} the {animal} wanted to {verb}. "Come with me, {b}," said {a}. {b} said, "I cannot {verb}, {a}." {a} said, "I will teach you, {b}." So {a} showed {b} how to {verb}. {b} tried again and again. At last, {b} could {verb}. {a} clapped and said, "You did it, {b}!"',
    'In a {place} far away, {a} and {b} found a {obj}. {a} said, "This {obj} is for {c}." {b} agreed. {a} and {b} walked to {c} with the {obj}. {c} was surprised. "For me?" asked {c}. "Yes, {c}," said {a}. {b} smiled. {c} hugged {a} and {b} and gave them a {obj2}.',
    '{a} was a {adj} {animal}. {a} had a little {obj}. One day, the wind took the {obj} away. {a} ran to {b} and said, "Help me, {b}!" {b} ran with {a}. They found the {obj} in the {place}. {a} said, "Thank you, {b}. You are a good friend." {b} said, "You are welcome, {a}."',
    'One day, {a} and {b} decided to {verb} in the {place}. {a} brought a {obj}. {b} brought a {obj2}. They met {c} near the {place2}. {c} said, "May I play with you, {a} and {b}?" {a} said, "Yes, {c}!" So {a}, {b} and {c} played until the sun went down. {a} said, "Good night, {b} and {c}."',
]


def build_corpus(out_path: str, n_stories: int, replay_bytes: int,
                 train_path: str, seed: int = 7) -> int:
    rng = random.Random(seed)
    with open(out_path, "wb") as f:
        for _ in range(n_stories):
            t = rng.choice(TEMPLATES)
            a, b, c = rng.sample(NAMES, 3)
            s = t.format(
                a=a, b=b, c=c,
                animal=rng.choice(ANIMALS), place=rng.choice(PLACES),
                place2=rng.choice(PLACES), obj=rng.choice(OBJECTS),
                obj2=rng.choice(OBJECTS), verb=rng.choice(VERBS),
                verb2=rng.choice(VERBS), adj=rng.choice(ADJS))
            f.write(s.encode("utf-8") + SEP)
        if replay_bytes > 0:
            with open(train_path, "rb") as rf:
                left = int(replay_bytes)
                while left > 0:
                    b = rf.read(min(left, 1 << 22))
                    if not b:
                        break
                    f.write(b)
                    left -= len(b)
    return os.path.getsize(out_path)


def load_state(path: str, device):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    cfg = ck["cfg"]
    model = build_iecnn(cfg, V).to(device)
    model.load_state_dict(ck["state_dict"])
    model.eval()
    return model, cfg, ck


@torch.no_grad()
def val_bpc(model, val: torch.Tensor, device, windows: int = 32,
            stride: int = 474) -> float:
    model.eval()
    tot, n = 0.0, 0
    for w in range(windows):
        i = w * T * stride
        if i + T + 1 > val.numel():
            break
        x = val[i:i + T].unsqueeze(0).to(device).long()
        y = val[i + 1:i + 1 + T].unsqueeze(0).to(device).long()
        lp = model(x)["final_log_probs"].reshape(-1, V)
        tot += F.nll_loss(lp, y.reshape(-1), reduction="sum").item()
        n += y.numel()
    return tot / max(n, 1) / math.log(2)


@torch.no_grad()
def natural_retention(model, val_raw: bytes, gen_bytes: int = 128,
                      n_prompt: int = 32) -> dict:
    ss = stories(val_raw)
    idx = [int(round(i * (len(ss) - 1) / max(n_prompt - 1, 1)))
           for i in range(n_prompt)]
    kept = total = 0
    rows = []
    model.eval()
    for i in idx:
        p = prompt_of(ss[i], 96).encode("utf-8")[:256]
        ents = entities(p.decode("utf-8", "replace"))
        if len(p) < 40 or not ents:
            continue
        x = torch.tensor(list(p), dtype=torch.long,
                         device=next(model.parameters()).device).unsqueeze(0)
        y = generate_bytes(model, x, gen_bytes, mode="greedy", ctx=256,
                           seed=1234)
        hit = [e for e in ents if _has_word(y, e)]
        kept += len(hit)
        total += len(ents)
        rows.append({"prompt": p.decode("utf-8", "replace"),
                     "out": y.decode("utf-8", "replace"),
                     "entities": ents, "retained": hit})
    return {"retention": kept / max(total, 1), "retained": kept,
            "entities": total, "rows": rows}


def save(path: str, cfg: dict, model, meta: dict):
    tmp = path + ".tmp"
    torch.save({"cfg": cfg, "kind": "iecnn", "row": meta,
                "state_dict": model.state_dict()}, tmp)
    os.replace(tmp, path)


# ---------------------------------------------------------------------------
# dot growth
# ---------------------------------------------------------------------------
def grow_model(model, cfg: dict, new_n: int, seed: int = 0):
    """Return a new model with `new_n` dots, old dots cloned + jittered.

    Only tensors whose shape changes on exactly one axis, from old_N to new_N,
    are touched; every other tensor is copied. This is all of DotPopulation
    for the sc3ev arm (p_layers=1, no per-dot region params), but the check is
    explicit so a future arm fails loudly instead of loading garbage.
    """
    old_n = int(cfg["model"]["n_dots"])
    if new_n <= old_n:
        raise ValueError(f"grow_model needs new_n > old_n ({new_n} <= {old_n})")
    old_sd = {k: v.detach().cpu().clone() for k, v in
              model.state_dict().items()}
    new_cfg = copy.deepcopy(cfg)
    new_cfg["model"]["n_dots"] = new_n
    cpu_model = build_iecnn(new_cfg, V)
    tgt_sd = cpu_model.state_dict()
    g = torch.Generator().manual_seed(seed)
    out, grown = {}, []
    idx = torch.arange(new_n) % old_n
    new_mask = (torch.arange(new_n) >= old_n).to(torch.float32)
    for k, tgt in tgt_sd.items():
        if k not in old_sd:
            raise RuntimeError(f"grow_model: {k} missing from checkpoint")
        src = old_sd[k]
        if src.shape == tgt.shape:
            out[k] = src
            continue
        if src.dim() != tgt.dim():
            raise RuntimeError(f"grow_model: {k} rank {src.dim()} -> {tgt.dim()}")
        axes = [i for i in range(src.dim()) if src.shape[i] != tgt.shape[i]]
        if len(axes) != 1:
            raise RuntimeError(
                f"grow_model: {k} changes on axes {axes}: "
                f"{tuple(src.shape)} -> {tuple(tgt.shape)}")
        ax = axes[0]
        if src.shape[ax] != old_n or tgt.shape[ax] != new_n:
            raise RuntimeError(
                f"grow_model: {k} changed axis {ax} is not the dot axis: "
                f"{src.shape[ax]} -> {tgt.shape[ax]}")
        grown_t = src.index_select(ax, idx).clone()
        noise = torch.randn(grown_t.shape, generator=g, dtype=grown_t.dtype)
        shape = [1] * grown_t.dim()
        shape[ax] = new_n
        grown_t = grown_t + noise * new_mask.view(shape) * 0.02
        out[k] = grown_t
        grown.append(k)
    missing = set(tgt_sd) - set(out)
    if missing:
        raise RuntimeError(f"grow_model: unbuilt keys {sorted(missing)[:5]}")
    cpu_model.load_state_dict(out, strict=True)
    return cpu_model, new_cfg, grown


def grow_selftest(cfg: dict, new_n: int, device) -> None:
    small = copy.deepcopy(cfg)
    small["model"].update({
        "n_dots": int(cfg["model"]["n_dots"]), "n_passes": 1,
        "d": 32, "d_s": 24, "d_q": 8, "d_v": 16,
        "head_post": 64, "head_post_layers": 1, "spans": [4]})
    sm = build_iecnn(small, V)
    sm2, cfg2, names = grow_model(sm, small, new_n, seed=0)
    sm2 = sm2.to(device)
    x = torch.randint(0, V, (2, 16), device=device)
    with torch.no_grad():
        out = sm2(x)
    shape = tuple(out["final_log_probs"].shape)
    if shape != (2, 16, V):
        raise RuntimeError(f"grow selftest output {shape}")
    print("GROW SELFTEST OK", len(names), "grown tensors", flush=True)


# ---------------------------------------------------------------------------
# training
# ---------------------------------------------------------------------------
def fit(model, cfg, train, val, val_raw, out_dir: str, tag: str,
        minutes: float, lr: float, device, eval_every: float = 300.0,
        eval_prompts: int = 32, eval_bytes: int = 128) -> dict:
    opt = torch.optim.AdamW(model.parameters(), lr=lr,
                            betas=(0.9, 0.95), weight_decay=0.01)
    g = torch.Generator().manual_seed(123)
    span = train.numel() - T - 1
    t0 = time.time()
    deadline = t0 + minutes * 60
    step = 0
    next_eval = t0
    next_save = t0 + 600.0
    best_ret = -1.0
    best_bpc = None
    best_path = os.path.join(out_dir, f"best_{tag}.pt")
    last_path = os.path.join(out_dir, f"last_{tag}.pt")
    history = []
    while time.time() < deadline:
        model.train()
        i = (torch.rand(B, generator=g) * span).long()
        x = torch.stack([train[j:j + T] for j in i]).to(device).long()
        y = torch.stack([train[j + 1:j + 1 + T] for j in i]).to(device).long()
        frac = min(1.0, (time.time() - t0) / max(deadline - t0, 1.0))
        cur_lr = lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * frac)))
        for grp in opt.param_groups:
            grp["lr"] = cur_lr
        out = model(x)
        loss = F.cross_entropy(out["final_log_probs"].reshape(-1, V),
                               y.reshape(-1))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        step += 1
        el = time.time()
        if el >= next_eval:
            bpc = val_bpc(model, val, device)
            ret = natural_retention(model, val_raw, gen_bytes=eval_bytes,
                                    n_prompt=eval_prompts)
            model.train()
            rec = {"tag": tag, "step": step, "sec": round(el - t0, 1),
                   "loss": round(loss.item(), 4), "bpc": round(bpc, 4),
                   "retention": round(ret["retention"], 4),
                   "retained": ret["retained"], "entities": ret["entities"]}
            history.append(rec)
            print("EVAL " + json.dumps(rec), flush=True)
            if ret["retention"] > best_ret:
                best_ret = ret["retention"]
                best_bpc = bpc
                save(best_path, cfg, model, {"stage": f"best_{tag}", **rec})
                print("SAVED BEST", best_path, flush=True)
            next_eval = el + eval_every
        if el >= next_save:
            save(last_path, cfg, model, {"stage": f"last_{tag}", "step": step})
            print("SAVED LAST", last_path, flush=True)
            next_save = el + 600.0
    save(last_path, cfg, model, {"stage": f"last_{tag}", "step": step})
    return {"tag": tag, "steps": step, "best_retention": best_ret,
            "best_bpc": best_bpc, "best_path": best_path,
            "last_path": last_path, "history": history}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--train", required=True)
    ap.add_argument("--val", required=True)
    ap.add_argument("--minutes", type=float, default=45)
    ap.add_argument("--grow-to", type=int, default=0)
    ap.add_argument("--grow-minutes", type=float, default=45)
    ap.add_argument("--out", default="/kaggle/working/ft")
    ap.add_argument("--stories", type=int, default=250_000)
    ap.add_argument("--replay-mb", type=int, default=80)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--grow-lr", type=float, default=5e-4)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device", dev, flush=True)
    model, cfg, ck = load_state(args.ckpt, dev)
    print("loaded", sum(p.numel() for p in model.parameters()), "params",
          "dots", cfg["model"]["n_dots"], flush=True)

    data_path = os.path.join(args.out, "name_corpus.bin")
    n = build_corpus(data_path, args.stories, args.replay_mb << 20,
                     args.train)
    print("corpus", n, "bytes", flush=True)
    raw = open(data_path, "rb").read()
    train = torch.frombuffer(raw, dtype=torch.uint8)
    val_raw = open(args.val, "rb").read()
    val = torch.frombuffer(val_raw, dtype=torch.uint8)
    print("val", val.numel(), "bpc at start",
          round(val_bpc(model, val, dev), 4), flush=True)

    base = natural_retention(model, val_raw)
    print("start retention", round(base["retention"], 4),
          f"({base['retained']}/{base['entities']})", flush=True)
    save(os.path.join(args.out, "start.pt"), cfg, model,
         {"stage": "start", "retention": base["retention"]})

    if args.grow_to > 0:
        grow_selftest(cfg, args.grow_to, dev)

    res1 = fit(model, cfg, train, val, val_raw, args.out, "phase1",
               args.minutes, args.lr, dev)
    print("PHASE1 " + json.dumps({k: v for k, v in res1.items()
                                  if k != "history"}), flush=True)

    summary = {"base_retention": base["retention"], "phase1": res1}
    if args.grow_to > 0:
        src = res1["best_path"] if os.path.exists(res1["best_path"]) \
            else res1["last_path"]
        model, cfg, _ = load_state(src, dev)
        print("growing from", src, "dots", cfg["model"]["n_dots"],
              "->", args.grow_to, flush=True)
        model, cfg, grown = grow_model(model, cfg, args.grow_to,
                                       seed=args.seed)
        model = model.to(dev)
        print("grew", len(grown), "tensors", flush=True)
        grown_path = os.path.join(args.out, f"grown{args.grow_to}.pt")
        save(grown_path, cfg, model, {"stage": "grown", "from": src})
        bpc0 = val_bpc(model, val, dev)
        ret0 = natural_retention(model, val_raw)
        model.train()
        print("GROWN bpc", round(bpc0, 4), "retention",
              round(ret0["retention"], 4), flush=True)
        res2 = fit(model, cfg, train, val, val_raw, args.out,
                   f"grown{args.grow_to}", args.grow_minutes,
                   args.grow_lr, dev)
        print("PHASE2 " + json.dumps({k: v for k, v in res2.items()
                                      if k != "history"}), flush=True)
        summary["grown_bpc0"] = bpc0
        summary["grown_retention0"] = ret0["retention"]
        summary["phase2"] = res2

    with open(os.path.join(args.out, "summary.json"), "w") as f:
        json.dump(summary, f, indent=1)
    print("SUMMARY " + json.dumps(summary), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
