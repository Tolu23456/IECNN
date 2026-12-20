"""Arm registry: equal-wall-clock A/B of IECNN variants vs transformers.

Every arm gets the same data bytes, batch, context, optimizer and wall-clock
budget on the same 2-vCPU box. Reports params, steps, tokens seen, s/step,
val bpc at each mark, val bpc when the arm finishes, and bpc interpolated at
the token count EVERY arm reached (equal-token comparison), plus a pointer
diversity audit for IECNN arms.

Run:  PYTHONPATH=. python3 -u scripts/ab_small.py [budget_s] [arm,arm,...]
"""
from __future__ import annotations

import json
import math
import os
import sys
import time

import torch
import torch.nn.functional as F

from models.baselines import build_transformer_baseline
from models.iecnn import build_iecnn
from models.memory import region1_rows
from scripts.arm_specs import iecnn as _iecnn_spec

BUDGET = float(sys.argv[1]) if len(sys.argv) > 1 else 150.0
ONLY = sys.argv[2].split(",") if len(sys.argv) > 2 else None
# Throughput knobs (both arms always get the same value: this is a property
# of the machine/harness, never of one architecture).
B = int(os.environ.get("ARM_B", 8))
torch.set_num_threads(int(os.environ.get("ARM_THREADS", 2)))
# Context, corpus and val sampling are harness knobs (both arms always get
# the same value). Defaults reproduce the 2-vCPU toy exactly.
T = int(os.environ.get("ARM_T", 64))
TRAIN_PATH = os.environ.get("ARM_TRAIN", "data/toy_train.txt")
VAL_PATH = os.environ.get("ARM_VAL", "data/toy_val.txt")
N_TRAIN = int(os.environ.get("ARM_NTRAIN", 4_000_000))
N_VAL = int(os.environ.get("ARM_NVAL", 60_000))
VALW = int(os.environ.get("ARM_VALW", 160))
# val windows are contiguous from the start by default (the toy val is only
# 60 KB). On a multi-MB val set set ARM_VALSTRIDE>1 to spread the windows
# over the whole file instead of scoring only its first 40 KB.
VALSTRIDE = int(os.environ.get("ARM_VALSTRIDE", 1))
V = 256                      # byte-level toy vocab
# Mark interval (seconds). 30 s is right for a 180-900 s screen, but a 3-hour
# arm would spend 360 val evals doing it; long runs raise this.
MARK_S = float(os.environ.get("ARM_MARK_S", 30.0))
# Generation is diagnostic, not training: off by default so screening sessions
# stay byte-identical to the ledger's arms, on for long runs where "what does
# it say" is the point.
GEN_ON = os.environ.get("ARM_GEN", "") not in ("", "0")
GEN_N = int(os.environ.get("ARM_GEN_N", "240"))
GEN_PROMPT = int(os.environ.get("ARM_GEN_PROMPT", "120"))
GEN_TEMP = float(os.environ.get("ARM_GEN_TEMP", "0.7"))
GEN_TOPK = int(os.environ.get("ARM_GEN_TOPK", "40"))
GEN_SEED = int(os.environ.get("ARM_GEN_SEED", "1234"))


# --------------------------------------------------------------------------
# config builders
# --------------------------------------------------------------------------
def iecnn(*args, **kwargs):
    """The shared builder, with this harness's context length `T` bound."""
    kwargs.setdefault("seq_len", T)
    return _iecnn_spec(*args, **kwargs)
def tf(d_model=96, n_heads=4, n_layers=3, ngram_bias=0, window=0):
    return {"model": {"kind": "transformer", "d_model": d_model,
                      "n_heads": n_heads, "n_layers": n_layers,
                      "ngram_bias": ngram_bias, "window": window},
            "data": {"seq_len": T}}


ARMS = {
    "tf-d96-l3": ("transformer", lambda: tf(96, 4, 3)),
    "iecnn-gru": ("iecnn", lambda: iecnn("gru", False)),
    "iecnn-lug": ("iecnn", lambda: iecnn("lug", False)),
    "iecnn-lean": ("iecnn", lambda: iecnn("gru", True)),
    "iecnn-nologit": ("iecnn", lambda: iecnn("gru", False, per_dot_logits=False)),
    "iecnn-lite": ("iecnn", lambda: iecnn("lug", True, per_dot_logits=False)),
    "iecnn-lite-p2": ("iecnn", lambda: iecnn("lug", True, n_passes=2,
                                             per_dot_logits=False)),
    "iecnn-lite-n4": ("iecnn", lambda: iecnn("lug", True, n_dots=4,
                                             per_dot_logits=False)),
    "iecnn-lite-p2n4": ("iecnn", lambda: iecnn("lug", True, n_passes=2,
                                               n_dots=4, per_dot_logits=False)),
    "iecnn-lite-fast": ("iecnn", lambda: iecnn("lug", True, n_passes=2,
                                               n_dots=4, d_s=64, d=96,
                                               per_dot_logits=False)),
    "iecnn-lite-sec": ("iecnn", lambda: iecnn("lug", True, per_dot_logits=False,
                                              read_mode="secluded")),
    "iecnn-lite-sec-k4": ("iecnn", lambda: iecnn(
        "lug", True, per_dot_logits=False, read_mode="secluded",
        seclusion_topk=4)),
    "iecnn-gru-ds64": ("iecnn", lambda: iecnn("gru", False, d_s=64)),
    "iecnn-lite-ds64": ("iecnn", lambda: iecnn("lug", True, d_s=64,
                                               per_dot_logits=False)),
    "iecnn-lite-p2n4-ds64": ("iecnn", lambda: iecnn(
        "lug", True, n_passes=2, n_dots=4, d_s=64, per_dot_logits=False)),
    "iecnn-lite-p2n4-ds80": ("iecnn", lambda: iecnn(
        "lug", True, n_passes=2, n_dots=4, d_s=80, per_dot_logits=False)),
    "iecnn-lite-p2n4-d192": ("iecnn", lambda: iecnn(
        "lug", True, n_passes=2, n_dots=4, d_s=64, d=192,
        per_dot_logits=False)),
    "iecnn-lite-p2n4-d256": ("iecnn", lambda: iecnn(
        "lug", True, n_passes=2, n_dots=4, d_s=64, d=256,
        per_dot_logits=False)),
    "tf-d96-l6": ("transformer", lambda: tf(96, 4, 6)),
    "iecnn-p2n4-lr2e3": ("iecnn", lambda: iecnn(
        "lug", True, n_passes=2, n_dots=4, d_s=64, per_dot_logits=False),
        {"lr": 2e-3}),
    "iecnn-p2n4-lr3e3": ("iecnn", lambda: iecnn(
        "lug", True, n_passes=2, n_dots=4, d_s=64, per_dot_logits=False),
        {"lr": 3e-3}),
    "iecnn-p2n4-lr3e4": ("iecnn", lambda: iecnn(
        "lug", True, n_passes=2, n_dots=4, d_s=64, per_dot_logits=False),
        {"lr": 3e-4}),
    "iecnn-p2n4-cos": ("iecnn", lambda: iecnn(
        "lug", True, n_passes=2, n_dots=4, d_s=64, per_dot_logits=False),
        {"sched": "cos"}),
    "tf-d96-l3-cos": ("transformer", lambda: tf(96, 4, 3), {"sched": "cos"}),
    "iecnn-lr2-cos": ("iecnn", lambda: iecnn(
        "lug", True, n_passes=2, n_dots=4, d_s=64, per_dot_logits=False),
        {"lr": 2e-3, "sched": "cos"}),
    "iecnn-lr2-plain": ("iecnn", lambda: iecnn(
        "lug", True, n_passes=2, n_dots=4, d_s=64, per_dot_logits=False),
        {"lr": 2e-3}),
    "iecnn-lr2-p1": ("iecnn", lambda: iecnn(
        "lug", True, n_passes=1, n_dots=4, d_s=64, per_dot_logits=False),
        {"lr": 2e-3}),
    "tf-swa-cro": ("transformer", lambda: tf(96, 4, 3),
                   {"swa": 0.995, "compile": "reduce-overhead"}),
    "tf-swa-c": ("transformer", lambda: tf(96, 4, 3),
                 {"swa": 0.995, "compile": True}),
    "tf-swa-w3-c": ("transformer", lambda: tf(96, 4, 3, window=3),
                    {"swa": 0.995, "compile": True}),
    "tf-swa-w8-c": ("transformer", lambda: tf(96, 4, 3, window=8),
                    {"swa": 0.995, "compile": True}),
    "tf-swa-w32-c": ("transformer", lambda: tf(96, 4, 3, window=32),
                     {"swa": 0.995, "compile": True}),
    "tf-swa-s1": ("transformer", lambda: tf(96, 4, 3),
                  {"swa": 0.995, "seed": 1}),
    "tf-swa-b64": ("transformer", lambda: tf(96, 4, 3),
                   {"swa": 0.995, "batch": 64}),
    "tf-swa-b128": ("transformer", lambda: tf(96, 4, 3),
                    {"swa": 0.995, "batch": 128}),
    "tf-d192-l6": ("transformer", lambda: tf(192, 4, 6), {"swa": 0.995}),
    "tf-d128-l4": ("transformer", lambda: tf(128, 4, 4), {"swa": 0.995}),
    "tf-d128-l3-c": ("transformer", lambda: tf(128, 4, 3),
                     {"swa": 0.995, "compile": True}),
    "tf-swa-b32": ("transformer", lambda: tf(96, 4, 3),
                   {"swa": 0.995, "batch": 32}),
    "tf-swa": ("transformer", lambda: tf(96, 4, 3), {"swa": 0.995}),
    "tf-swa-ng": ("transformer", lambda: tf(96, 4, 3, ngram_bias=32),
                  {"swa": 0.995}),
    "iecnn-lr2-plain-swa": ("iecnn", lambda: iecnn(
        "lug", True, n_passes=2, n_dots=4, d_s=64, per_dot_logits=False),
        {"lr": 2e-3, "swa": 0.995}),
    "tf-lr2": ("transformer", lambda: tf(96, 4, 3), {"lr": 2e-3}),
    "tf-lr2-swa99": ("transformer", lambda: tf(96, 4, 3),
                     {"lr": 2e-3, "swa": 0.99}),
    "tf-lr2-cos": ("transformer", lambda: tf(96, 4, 3),
                   {"lr": 2e-3, "sched": "cos"}),
    "tf-d96-l3-ctl": ("transformer", lambda: tf(96, 4, 3)),
    # --- live hidden-head frontier control + SwiGLU block (2/3 width) -----
    # The removed global read/decay terms are gone; the block stack, LN,
    # reread and SwiGLU are the live path. SwiGLU uses head_post=341 at
    # 3*128*341 ~= 2*128*512 MACs, iso-parameter with its GELU control.
    "iecnn-n3-x5-p1-ln-decay-d128-w512-rr2-c": ("iecnn", lambda: iecnn(
        "lug", True, n_passes=1, n_dots=3, d_s=96, d=128,
        per_dot_logits=False, spans=(8,), head_post=512, head_post_layers=5,
        read_ln=True, head_ln=True, reread=2),
        {"lr": 2e-3, "swa": 0.99, "compile": True}),
    "iecnn-n3-x5-p1-ln-decay-d128-w341-rr2-c-glu": ("iecnn", lambda: iecnn(
        "lug", True, n_passes=1, n_dots=3, d_s=96, d=128,
        per_dot_logits=False, spans=(8,), head_post=341, head_post_layers=5,
        post_glu=True, read_ln=True, head_ln=True, reread=2),
        {"lr": 2e-3, "swa": 0.99, "compile": True}),
}


# --------------------------------------------------------------------------
# data
# --------------------------------------------------------------------------
def load(path: str, n: int) -> torch.Tensor:
    # uint8, not int64: the corpus is bytes, and a 1.9 GB TinyStories split is
    # 15.2 GB as int64 but 1.9 GB as uint8. The embedding is the only consumer
    # that needs int64, so batches cast their 32x256 rows at the model boundary
    # (A5 Round 5). This is what makes the full-corpus 7 h run fit in RAM.
    raw = open(path, "rb").read(n)
    return torch.frombuffer(raw, dtype=torch.uint8)


def _fingerprint(path: str, n: int) -> str:
    """md5 (first 10 hex) of the bytes actually used — hashed as RAW BYTES
    so it matches `md5sum`, not as an int64 tensor.

    The toy files on the lab VM were silently regenerated on 2026-11-18
    11:09 (book-disjoint split -> same-source split). Every arm moved 0.72
    bpc at once, which looked like a mechanism win until the corpus was
    hashed. Absolute bpc is only comparable between runs with the SAME
    fingerprint; the in-session control arm still governs every claim.

    Streamed in 1 MB chunks: reading a 1.9 GB split into a bytes object just
    to hash its first n bytes is a second full-corpus allocation.
    """
    import hashlib
    h = hashlib.md5()
    left = int(n)
    with open(path, "rb") as f:
        while left > 0:
            b = f.read(min(left, 1 << 20))
            if not b:
                break
            h.update(b)
            left -= len(b)
    return h.hexdigest()[:10]


train = load(TRAIN_PATH, N_TRAIN)
val = load(VAL_PATH, N_VAL)
# Device: the same harness runs on the 2-vCPU lab VM and on a GPU runner.
# Everything that depends on the machine (threads, device) is a harness knob,
# never an arm knob, so both arms in a session always share it.
_DEVNAME = os.environ.get("ARM_DEV") or (
    "cuda" if torch.cuda.is_available() else "cpu")
if _DEVNAME == "xla":
    # TPU lane. `torch.device("xla")` is not a real device string: the device
    # object only exists once torch_xla has initialised the runtime, so the
    # import has to come first. Everything downstream (batches, eval, the
    # optimizer) is device-agnostic, so this one branch is the whole port.
    import torch_xla.core.xla_model as xm
    DEV = xm.xla_device()
else:
    DEV = torch.device(_DEVNAME)
DATA_FP = f"{_fingerprint(TRAIN_PATH, N_TRAIN)}/{_fingerprint(VAL_PATH, N_VAL)}"
print(f"train={TRAIN_PATH} val={VAL_PATH} | tokens train={train.numel()} "
      f"val={val.numel()} | B={B} T={T} valw={VALW} stride={VALSTRIDE} V={V} "
      f"| device {DEV} | budget {BUDGET:.0f}s/arm | data_fp {DATA_FP}",
      flush=True)


_NT = None


def batches(seed: int = 0, n: int = None):
    n = B if n is None else int(n)
    g = torch.Generator().manual_seed(seed)
    span = train.numel() - T - 1
    while True:
        # torch.randint over a 4M range measured at 1.19 ms/step — 3.4% of a
        # whole 150 s toy step, paid identically by both arms and buying
        # nothing. torch.rand + scale is the same uniform draw, ~50x cheaper.
        i = (torch.rand(n, generator=g) * span).long()
        x = torch.stack([train[j:j + T] for j in i]).to(DEV, non_blocking=True).long()
        y = torch.stack([train[j + 1:j + 1 + T] for j in i]).to(DEV, non_blocking=True).long()
        yield x, y


@torch.no_grad()
def val_bpc(model, windows: int = None) -> float:
    windows = VALW if windows is None else windows
    model.eval()
    tot, n = 0.0, 0
    for w in range(windows):
        i = w * T * VALSTRIDE
        x = val[i:i + T].unsqueeze(0).to(DEV).long()
        y = val[i + 1:i + 1 + T].unsqueeze(0).to(DEV).long()
        if x.shape[1] < T:
            break
        lp = model(x)["final_log_probs"]
        tot += F.nll_loss(lp.reshape(-1, V), y.reshape(-1),
                          reduction="sum").item()
        n += y.numel()
    model.train()
    return tot / n / math.log(2)


@torch.no_grad()
def train_bpc(model, n_batches: int = 48) -> float:
    """In-sample bpc on fresh draws from the training split.

    The whole strategy turned on an unmeasured assumption: that the IECNN
    plateau at ~3.29 is a CAPACITY limit (train bpc also stuck) rather than
    overfitting (train bpc far below val). Every capacity knob was pruned on
    wall-clock grounds, so if the model is actually overfitting then the GPU
    capacity lane is the wrong direction entirely and cheap regularisation is
    the right one. One extra forward pass per batch settles it at ~1 s/arm.
    """
    model.eval()
    gen = batches(seed=1234)
    tot, n = 0.0, 0
    for _ in range(n_batches):
        b = next(gen)
        x, y = b[0], b[1]
        lp = model(x)["final_log_probs"]
        tot += F.nll_loss(lp.reshape(-1, V), y.reshape(-1),
                          reduction="sum").item()
        n += y.numel()
    model.train()
    return tot / n / math.log(2)


def gen_samples(model) -> dict:
    """What the trained arm actually says, from an unseen val prompt.

    bpc cannot show whether 0.03 bpc is *visible*: two arms 0.03 apart can
    differ by "the the the" vs a wiki sentence. Greedy and sampled decodes of
    the same prompt, printed beside the true continuation, make that legible.
    Never allowed to fail an arm (a 3-hour run must not die in its last
    second), so the caller wraps this in try/except.
    """
    from models.generate import generate_bytes
    prompt = val[:GEN_PROMPT].unsqueeze(0).to(DEV).long()
    truth = bytes(val[GEN_PROMPT:GEN_PROMPT + GEN_N].tolist())
    out = {"prompt": bytes(val[:GEN_PROMPT].tolist()).decode("utf-8", "replace"),
           "truth": truth.decode("utf-8", "replace")}
    for mode in ("greedy", "sample"):
        b = generate_bytes(model, prompt, GEN_N, mode=mode, temp=GEN_TEMP,
                           topk=GEN_TOPK, ctx=T, seed=GEN_SEED)
        out[mode] = b.decode("utf-8", "replace")
        print(f"=== GEN {mode} ({GEN_N} bytes, prompt {GEN_PROMPT} of VAL)\n"
              f"{out[mode]}", flush=True)
    return out


@torch.no_grad()
def pointer_audit(model) -> dict:
    """How the N dots pick tokens: distinct picks + distance distribution."""
    r = model.regions[0]
    g = torch.Generator().manual_seed(7)
    i = torch.randint(0, train.numel() - T - 1, (8,), generator=g)
    x = torch.stack([train[j:j + T] for j in i]).to(DEV).long()
    rows = region1_rows(model.embed(x))
    # Replicate the read the model actually makes: read_ln'd rows when the
    # arm has it, then the static-query contiguous window read.
    r_in = (r.read_ln(rows) if getattr(r, "read_ln", None) is not None
            else rows)
    wind_k, _wv, valid = r._window_memory(r_in, x.device)
    nd = r.dots.N
    q0 = r.dots._sel(0, r.dots.q)
    if wind_k.dim() == 5:                       # per-dot keys (k_residual)
        scores = torch.einsum("bfwnj,nj->bfnw", wind_k, q0)
    else:
        scores = torch.einsum("bfwj,nj->bfnw", wind_k, q0)
    scores = scores / math.sqrt(r.d_q)
    scores = scores.masked_fill(~valid[None, :, None, :], float("-inf"))
    w = wind_k.shape[2]
    # The audit must honour no_lag0, or it reports a distance-0 read the model
    # is forbidden from making -- i.e. it would "confirm" the collapse in the
    # very arm designed to remove it.
    if getattr(r.dots, "no_lag0", False) and w > 1:
        scores = scores.masked_fill(
            torch.arange(w, device=scores.device) == w - 1, float("-inf"))
    idx = scores.argmax(-1)                                   # [B,T,N]
    distinct = torch.tensor([len(set(row.tolist()))
                             for row in idx.reshape(-1, idx.shape[-1])])
    offs = r._window_offsets(x.device)
    dist = (-offs)[idx].clamp_min(0).float()                   # [B,T,N]
    p = scores.softmax(-1)
    ent = -(p.clamp_min(1e-12).log() * p).sum(-1)              # [B,T,N]
    n = idx.shape[-1]
    return {
        "distinct_per_pos": round(distinct.float().mean().item(), 2),
        "all_same": round((distinct == 1).float().mean().item(), 3),
        "mean_dist_back": round(dist.float().mean().item(), 2),
        "frac_window_end": round((idx == (w - 1)).float().mean().item(), 3),
        "dot_dist_back": [round(v, 2)
                          for v in dist.reshape(-1, n).mean(0).tolist()],
        "dot_frac_end": [round(v, 3) for v in
                         (idx == (w - 1)).reshape(-1, n).float().mean(0).tolist()],
        "dot_read_entropy": [round(v, 3)
                             for v in ent.reshape(-1, n).mean(0).tolist()],
    }

SEED = int(os.environ.get("ARM_SEED", "0"))
# ARM_SLOW_GATE (s/step, 0 = off): abort the whole session if the FIRST
# heartbeat shows a step rate that no healthy host produces. The pool hands
# out throttled T4s at random -- the same tf arm has been measured at 0.0185,
# 0.336 and 0.366 s/step on the same device name and torch build -- and a
# throttled session is VOID: it sees 20x fewer tokens, so absolute bpc is
# meaningless and the arms are all undertrained. Checking at the first
# heartbeat costs ~30 s and saves the remaining arms (up to an hour).
#
# The threshold is deliberately loose (0.10 vs 0.0185 healthy tf / 0.027
# healthy x5): it is there to catch the 18-20x signature, not to police a
# mildly contended host, where in-session comparisons are still valid.
SLOW_GATE = float(os.environ.get("ARM_SLOW_GATE", "0") or 0.0)
# ARM_TOKENS (0 = off): stop the arm at an exact TOKEN count instead of at the
# wall clock. The pool hands out throttled T4s that are 18x slower on exactly
# the same software, and a wall-clock budget then buys 20x fewer tokens, so the
# number is meaningless. A token budget makes the run host-independent: a fast
# host and a throttled host train the SAME schedule and can differ only in
# s/step, which is reported separately. Warmup/cosine/EMA follow the token
# fraction when this is on, so the two runs match in token space too.
TOKENS = int(os.environ.get("ARM_TOKENS", "0") or 0)
# Hard wall-clock cap, only meaningful with ARM_TOKENS: a safety valve so one
# pathologically slow host cannot eat the whole session before the first save.
HARD_S = float(os.environ.get("ARM_HARD_S", "0") or 0.0)
# set False the first time a backend rejects torch._foreach_* (XLA does)
EMA_FOREACH = True
BASE_LR = float(os.environ.get("ARM_LR", "1e-3"))


def run(name: str, kind: str, model, lr: float = None,
        seed: int = None, sched: str = None, swa: float = 0.0,
        eval_model=None, batch: int = None, warm: int = None) -> dict:
    lr0 = BASE_LR if lr is None else float(lr)
    sd = SEED if seed is None else int(seed)
    torch.manual_seed(sd)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, betas=(0.9, 0.95),
                            weight_decay=0.01)
    n_par = sum(p.numel() for p in model.parameters())
    em = eval_model if eval_model is not None else model
    # per-arm batch override: same wall clock, same data, same everything
    # except how many rows a step carries (op-shape experiment; the harness
    # default is still one batch for the whole machine).
    nb = B if batch is None else int(batch)
    gen = batches(sd, nb)
    sched = sched or ""
    # Tail weight averaging (SWA/EMA). With a constant lr the last steps
    # bounce around the minimum; averaging the tail is a free variance
    # reduction (one extra eval, no extra training). Active only in the
    # last 55% of the budget, where the weights are already worth keeping.
    ema = None
    if swa:
        ema = [p.detach().clone() for p in model.parameters()]
    # torch.compile: the first calls trace/autotune and are 1-2 orders of
    # magnitude slower than a steady-state step. They must be paid BEFORE the
    # wall-clock budget starts, otherwise the arm is timed on its compiler.
    # The compile trace must be paid OUTSIDE the timed budget, or the arm is
    # timed on its compiler. This used to depend on the ARM_COMPILE env var,
    # which the Kaggle runner sets to 0, so every compiled arm in every batch
    # paid its trace inside the budget — worst for the region, which is the
    # arm with the most graph to trace. Per-arm `compile` now forces warmup.
    warm_steps = (int(os.environ.get("ARM_WARM", "10")) if warm is None else int(warm)) \
        if (warm is not None or os.environ.get("ARM_COMPILE") == "1") else 0
    for _ in range(warm_steps):
        b = next(gen)
        x, y = b[0], b[1]
        out = model(x)
        loss = F.cross_entropy(out["final_log_probs"].reshape(-1, V),
                               y.reshape(-1))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    t0 = time.time()
    step = 0
    marks = []
    next_mark = MARK_S
    # heartbeat: a slow machine (contended T4) otherwise looks identical to a
    # normal one for a full arm, because the s/step only appears in RESULT at
    # the end. This prints the live rate so a bad machine is caught in a
    # minute instead of fifteen. Diagnostic only: no effect on training.
    next_hb = 30.0
    # Periodic checkpoint: a 7 h arm must not be lost to a host eviction or a
    # kernel timeout at hour 6.5. Off unless ARM_SAVE and ARM_SAVE_EVERY are
    # set; writes the same file the end-of-arm save overwrites.
    save_dir = os.environ.get("ARM_SAVE")
    save_every = float(os.environ.get("ARM_SAVE_EVERY", "0") or 0.0)
    next_save = save_every
    tok = 0
    while True:
        el = time.time() - t0
        if TOKENS:
            if tok >= TOKENS:
                break
            if HARD_S > 0.0 and el > HARD_S:
                print(f"HARD CAP {name[:44]} at {tok / 1e6:.1f}M of "
                      f"{TOKENS / 1e6:.1f}M tok in {el:.0f}s -- saving what "
                      f"exists rather than losing the arm.", flush=True)
                break
        elif el >= BUDGET:
            break
        b = next(gen)
        x, y = b[0], b[1]
        # progress: token fraction when token-budgeted (host-independent),
        # wall clock otherwise. Both drive the same schedules.
        frac = min(1.0, tok / TOKENS) if TOKENS else min(1.0, el / BUDGET)
        warm = min(1.0, (step + 1) / 100.0)
        if sched == "cos":
            warm = warm * 0.5 * (1.0 + math.cos(math.pi * frac))
        cur_lr = lr0 * warm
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
        tok += nb * T
        if ema is not None and frac > 0.45:
            with torch.no_grad():
                if EMA_FOREACH:
                    try:
                        torch._foreach_mul_(ema, swa)
                        torch._foreach_add_(ema, list(model.parameters()),
                                            alpha=1.0 - swa)
                    except (RuntimeError, NotImplementedError):
                        # XLA does not fuse the foreach ops. The elementwise
                        # form is the same arithmetic; paying it per step is
                        # better than a lane that cannot run at all.
                        globals()["EMA_FOREACH"] = False
                else:
                    for e, p_ in zip(ema, model.parameters()):
                        e.mul_(swa).add_(p_.detach(), alpha=1.0 - swa)
        el = time.time() - t0
        if el >= next_hb:
            rate = el / max(step, 1)
            print(f"HB {name[:44]} step {step} {rate:.4f}s/step "
                  f"{tok / 1e6:.1f}M tok", flush=True)
            # A token budget makes a slow host valid (same tokens, more wall
            # clock), so the host gate is off by design in that mode: it would
            # abort the only sessions that can still answer the question.
            if not TOKENS and SLOW_GATE > 0.0 and rate > SLOW_GATE:
                print(f"VOID rate: {rate:.4f}s/step > gate {SLOW_GATE} "
                      f"at step {step} -- this session cannot produce a "
                      f"comparable bpc; stopping before the remaining arms. "
                      f"Check first for per-step validation (ARM_MARK_S=0 used "
                      f"to do this), then for a throttled host.", flush=True)
                raise SystemExit(0)
            next_hb += 30.0
        # MARK_S == 0 must mean "no markers", not "a marker every step".
        # `el >= next_mark` is true at every step when next_mark stays 0, so a
        # kernel that passed mark_s=0 ran a full 160-window validation inside
        # every training step: the arm then trained 18-20x fewer tokens in the
        # same wall clock and looked exactly like a throttled host. Five
        # sessions were aborted by ARM_SLOW_GATE on that signature before the
        # cause was found. The guard is the fix; the gate's message now points
        # at this failure mode instead of blaming the machine.
        if MARK_S > 0.0 and el >= next_mark:
            marks.append([int(step * nb * T), round(val_bpc(em), 4), step])
            next_mark += MARK_S
        if save_dir and save_every > 0.0 and el >= next_save:
            try:
                sp = os.path.join(save_dir, name.replace("/", "_") + ".pt")
                tmp = sp + ".tmp"
                torch.save({"cfg": getattr(em, "cfg", {}), "kind": kind,
                            "row": {"arm": name, "steps": step,
                                    "tokens": step * nb * T,
                                    "s_per_step": round(el / max(step, 1), 4)},
                            "state_dict": em.state_dict()}, tmp)
                os.replace(tmp, sp)
                print(f"CKPT {sp} step {step} {tok/1e6:.1f}M tok", flush=True)
            except Exception as e:  # noqa: BLE001 - never kill the run
                print(f"CKPT FAIL {type(e).__name__}: {e}", flush=True)
            next_save += save_every
    # One final raw marker at the true total: a token-budgeted run breaks at
    # the top of the loop, so the last 30 s marker can sit below the total and
    # bpc_at() would clamp to it (A5 Round 5). The wall-clock 900/30 rows
    # already align at the total, but this makes the invariant unconditional.
    if MARK_S > 0.0 and (not marks or marks[-1][0] != step * nb * T):
        marks.append([int(step * nb * T), round(val_bpc(em), 4), step])
    el = time.time() - t0
    if ema is not None:
        with torch.no_grad():
            for p, a in zip(model.parameters(), ema):
                p.copy_(a)
    final = round(val_bpc(em), 4)
    tr_bpc = round(train_bpc(em), 4)
    row = {"arm": name, "kind": kind, "seed": sd, "lr": lr0, "sched": sched,
           "swa": swa, "data_fp": DATA_FP,
           "params": n_par, "steps": step,
           "tokens": step * nb * T, "s_per_step": round(el / max(step, 1), 4),
           "s_per_1k_tokens": round(el / max(step * nb * T / 1000, 1e-9), 3),
           "curve": marks, "bpc_final": final, "bpc_train": tr_bpc}
    if TOKENS:
        row["target_tokens"] = TOKENS
    if kind == "iecnn":
        row["pointers"] = pointer_audit(em)
    if GEN_ON:
        try:
            row["gen"] = gen_samples(em)
        except Exception as e:  # noqa: BLE001 - never lose a trained arm
            row["gen"] = {"error": f"{type(e).__name__}: {e}"}
            print(f"GEN FAIL {name}: {type(e).__name__}: {e}", flush=True)
    print("RESULT " + json.dumps(row), flush=True)
    return row


def bpc_at(marks, tokens: int):
    """Linear interpolation of the (tokens, bpc) curve at a token count."""
    pts = [(m[0], m[1]) for m in marks]
    if not pts or tokens < pts[0][0]:
        return None
    if tokens >= pts[-1][0]:
        return pts[-1][1]
    for (t0_, b0), (t1_, b1) in zip(pts, pts[1:]):
        if t0_ <= tokens <= t1_:
            f = (tokens - t0_) / max(t1_ - t0_, 1)
            return round(b0 + f * (b1 - b0), 4)
    return pts[-1][1]


def main():
    names = ONLY or list(ARMS)
    rows = []
    if os.environ.get("ARM_DRY") == "1":
        # Smoke-test EVERY arm (config builds + one fwd/bwd on a real batch)
        # before any long run is launched. A NameError in one arm used to
        # burn a whole batch: the log showed nothing but a traceback.
        ok = 0
        for name in names:
            entry = ARMS[name]
            kind, mk = entry[0], entry[1]
            torch.manual_seed(0)
            try:
                # .to(DEV) matters: without it the dry pass builds a CPU model,
                # feeds it a CUDA batch and "fails" on the GPU machine, which
                # is the opposite of what a pre-flight check is for.
                cfg = mk()
                model = (build_transformer_baseline(cfg, V) if kind == "transformer"
                         else build_iecnn(cfg, V)).to(DEV)
                b = next(batches(0))
                x, y = b[0], b[1]
                out = model(x)
                loss = F.cross_entropy(out["final_log_probs"].reshape(-1, V),
                                       y.reshape(-1))
                loss.backward()
                # the paths a long run dies in, exercised once: val scoring,
                # pointer audit and generation. Each is cheap at this size.
                vb = val_bpc(model)
                extra = ""
                if GEN_ON:
                    g = gen_samples(model)
                    extra = f"  gen {len(g['greedy'])}B"
                    if kind == "iecnn":
                        pointer_audit(model)
                print(f"DRY OK   {name:<28}"
                      f"{sum(p.numel() for p in model.parameters()):>9} params"
                      f"  loss {loss.item():.3f}  val {vb:.3f}{extra}",
                      flush=True)
                ok += 1
            except Exception as e:  # noqa: BLE001 - report and keep going
                print(f"DRY FAIL {name:<28}{type(e).__name__}: {e}", flush=True)
        print(f"DRY {ok}/{len(names)} arms ok", flush=True)
        return
    for name in names:
        entry = ARMS[name]
        kind, mk = entry[0], entry[1]
        opts = entry[2] if len(entry) > 2 else {}
        torch.manual_seed(opts.get("seed", SEED))
        cfg = mk()
        model = (build_transformer_baseline(cfg, V) if kind == "transformer"
                 else build_iecnn(cfg, V)).to(DEV)
        print(f"--- {name} ({sum(p.numel() for p in model.parameters())} params"
              f"{', lr ' + str(opts['lr']) if 'lr' in opts else ''})", flush=True)
        inner = model
        # Per-arm compile: the global env switch stays the harness default, but
        # an arm may opt in so compile-vs-eager can be measured in ONE session
        # (across two sessions it would be confounded by tf drift). Compile
        # pays only if its warmup, which comes out of the same 180 s budget, is
        # repaid by the faster steady-state step.
        cflag = opts.get("compile", os.environ.get("ARM_COMPILE") == "1")
        if cflag:
            # `compile` is either True or a torch.compile mode name
            # ("reduce-overhead" = CUDA graphs; static B/T here, so it should
            # apply).
            mode = cflag if isinstance(cflag, str) else None
            model = (torch.compile(model, mode=mode) if mode
                     else torch.compile(model))
        # `compile` is consumed HERE: passing it on to run() is a TypeError, and
        # that killed a whole session after the first arm had trained (the GPU
        # slot is the scarce resource, so knobs are stripped, not forwarded).
        run_opts = {k: v for k, v in opts.items() if k != "compile"}
        if opts.get("compile"):
            run_opts.setdefault("warm", 10)
        try:
            r = run(name, kind, model, eval_model=inner, **run_opts)
            rows.append(r)
            if os.environ.get("ARM_SAVE"):
                # keep the weights: the bpc table cannot answer "what does
                # this model actually say", and post-hoc analyses (which val
                # positions two arms disagree on, repeat-distance bucketing)
                # need the trained parameters. ~2 MB per arm.
                sp = os.path.join(os.environ["ARM_SAVE"],
                                  name.replace("/", "_") + ".pt")
                torch.save({"cfg": cfg, "kind": kind, "row": r,
                            "state_dict": inner.state_dict()}, sp)
                print(f"SAVED {sp}", flush=True)
        except Exception as e:  # noqa: BLE001
            # One broken arm must not cost the other arms their session: the
            # failure is printed loudly and the summary simply lacks the arm.
            print(f"ARM FAIL {name:<26}{type(e).__name__}: {e}", flush=True)

    common_tok = min(r["tokens"] for r in rows)
    # "token budget", not "equal tokens": a hard cap can truncate arms, and the
    # honest comparison point in that case is the COMMON token count, printed
    # beside it. The wall-clock mode really is equal by construction.
    mode = (f"token budget {TOKENS/1e6:.1f}M/arm" if TOKENS
            else f"equal wall-clock {BUDGET:.0f}s/arm")
    print(f"\n=== SUMMARY ({mode}, common {common_tok/1e6:.2f}M tokens) ===",
          flush=True)
    hdr = f"{'arm':<18}{'params':>8}{'steps':>7}{'tokens':>9}{'s/step':>9}" \
          f"{'s/1k tok':>10}{'bpc_fin':>9}{'bpc@eqtok':>11}{'bpc_tr':>8}{'gap':>7}"
    print(hdr, flush=True)
    for r in rows:
        be = bpc_at(r["curve"], common_tok)
        gap = r["bpc_train"] - r["bpc_final"]
        print(f"{r['arm']:<18}{r['params']:>8}{r['steps']:>7}"
              f"{r['tokens']/1e6:>8.2f}M{r['s_per_step']:>9.4f}"
              f"{r['s_per_1k_tokens']:>10.4f}{r['bpc_final']:>9.4f}"
              f"{('%.4f' % be) if be is not None else '   -':>11}"
              f"{r['bpc_train']:>8.4f}{gap:>+7.4f}", flush=True)
        if "pointers" in r:
            print(f"{'':<18}pointers {r['pointers']}", flush=True)
    print("\nJSON " + json.dumps(rows), flush=True)


if __name__ == "__main__":
    main()
