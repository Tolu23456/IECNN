"""What do the dots add on the text the model itself writes?

The batch results say which arm has the best bpc. They do not say how the
committee behaves on self-generated text -- the regime any self-training loop
would visit. This loads one trained checkpoint, fixes every weight, and runs
teacher-forced scoring on the model's own samples versus real val passages:

    full     the checkpoint as trained
    dropk    dot k removed from the committee
    onlyk    force a one-hot pool onto dot k

Reported per condition: bpc on self-generated text, bpc on real text, the
self-minus-real gap, and each dot's agreement with the emitted byte. Samples
for the unmodified model are printed so the ablation can be read beside the
text that produced it. The removed copy channel is no longer part of this
probe.

Usage:
  PYTHONPATH=. python3 scripts/probe_generation_ablation.py ckpt.pt [...]
Reads ARM_T / ARM_VAL / ARM_NVAL / ARM_VALW / ARM_VALSTRIDE like the harness.
"""
from __future__ import annotations

import argparse
import math
import os
import time

import torch

from models.generate import generate_bytes
from scripts.probe_channels import T, V, load_model

VAL_PATH = os.environ.get("ARM_VAL", "data/toy_val.txt")
N_VAL = int(os.environ.get("ARM_NVAL", "5_000_000"))
VALSTRIDE = int(os.environ.get("ARM_VALSTRIDE", "122"))

DOT_BYTES = int(os.environ.get("GA_DOT_BYTES", "96"))
DOT_PROMPTS = int(os.environ.get("GA_DOT_PROMPTS", "8"))
SAMPLE_PROMPTS = int(os.environ.get("GA_SAMPLE_PROMPTS", "4"))
SAMPLE_BYTES = int(os.environ.get("GA_SAMPLE_BYTES", "80"))


# --------------------------------------------------------------------------
# measurements
# --------------------------------------------------------------------------
def score_bpc(model, ids, start: int, kwargs: dict | None = None) -> float:
    """Teacher-forced bpc of positions >= start (predicting ids[start:])."""
    x = torch.tensor(list(ids), dtype=torch.long)[None]
    with torch.no_grad():
        lp = model(x, **(kwargs or {}))["final_log_probs"][0]
    lo, hi = start - 1, x.numel() - 1
    y = x[0, 1:]
    nll = -lp[lo:hi].gather(1, y[lo:hi, None]).mean().item()
    return nll / math.log(2)


def decode(model, prompt_ids, n: int, mode: str = "greedy",
           seed: int = 1234, kwargs: dict | None = None) -> bytes:
    p = torch.tensor(list(prompt_ids), dtype=torch.long)[None]
    return generate_bytes(model, p, n, mode=mode, temp=0.7, topk=40,
                          seed=seed, model_kwargs=kwargs)


def val_bpc(model, val, starts) -> float:
    """Recompute the harness bpc. The transformer's position table is exactly
    T, so it is scored on T tokens (T-1 predictions) and the dot model on
    T+1 (T predictions); feeding T+1 to the transformer raises."""
    is_tf = not getattr(model, "regions", None)
    n = 0
    tot = 0.0
    for o in starts:
        span = T if is_tf else T + 1
        tot += score_bpc(model, val[o:o + span].tolist(), 1) * (span - 1)
        n += span - 1
    return tot / n


def dots(model, val, dot_conds, device) -> None:
    prompts = [val[700 + i * 1201:748 + i * 1201].tolist()
               for i in range(DOT_PROMPTS)]
    self_seqs = []
    for pr in prompts:
        g = decode(model, pr, DOT_BYTES, "sample", seed=99)
        self_seqs.append((pr + list(g), len(pr)))
    real_seqs = []
    for k in range(DOT_PROMPTS):
        o = 4000 + k * T * VALSTRIDE
        real_seqs.append((val[o:o + T].tolist(), 1))

    print(f"\n-- Q3 dots: teacher-forced bpc of {DOT_PROMPTS} x {DOT_BYTES}B "
          f"SELF-generated vs REAL val text --", flush=True)
    print(f"{'cond':<10}{'self':>9}{'real':>9}{'self-real':>11}", flush=True)
    for label, kw in dot_conds:
        s = sum(score_bpc(model, ids, st, kw) for ids, st in self_seqs)
        s /= len(self_seqs)
        r = sum(score_bpc(model, ids, st, kw) for ids, st in real_seqs)
        r /= len(real_seqs)
        print(f"{label:<10}{s:>9.4f}{r:>9.4f}{s - r:>+11.4f}", flush=True)

    print("\n  per-dot agreement with the EMITTED byte (self text):",
          flush=True)
    heads = []
    for label, kw in dot_conds:
        if "pool_only_dot" not in kw:
            continue
        agree = n = 0
        for ids, st in self_seqs:
            x = torch.tensor(ids, dtype=torch.long)[None]
            with torch.no_grad():
                lp = model(x, **kw)["final_log_probs"][0]
            lo, hi = st - 1, x.numel() - 1
            y = x[0, 1:]
            agree += int((lp[lo:hi].argmax(-1) == y[lo:hi]).sum())
            n += hi - lo
        heads.append((label, agree / n))
    print("   " + "  ".join(f"{k} {v:.3f}" for k, v in heads), flush=True)


def samples(model, val) -> None:
    print(f"\n-- samples: temp 0.7 / top-40 / seed 1234, {SAMPLE_BYTES}B --",
          flush=True)
    for i in range(SAMPLE_PROMPTS):
        o = 9000 + i * 2411
        pr = val[o:o + 48].tolist()
        g = decode(model, pr, SAMPLE_BYTES, "sample", seed=1234)
        print(f"\n  [full] prompt: "
              f"{bytes(pr).decode('latin-1')!r}", flush=True)
        print(f"  [full] text:   {g.decode('latin-1')!r}", flush=True)


# --------------------------------------------------------------------------
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpts", nargs="+")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--windows", type=int, default=160)
    args = ap.parse_args()
    device = torch.device(args.device)

    raw = open(VAL_PATH, "rb").read(N_VAL)
    val = torch.frombuffer(raw, dtype=torch.uint8).long()
    starts = [w * T * VALSTRIDE for w in range(args.windows)
              if w * T * VALSTRIDE + T + 1 <= val.numel()]
    print(f"val {N_VAL} bytes | {len(starts)}x{T} stride {VALSTRIDE} | "
          f"{DOT_PROMPTS} x {DOT_BYTES}B self-scored", flush=True)

    dot_seen = False
    for path in args.ckpts:
        model, ck = load_model(path, device)
        row = ck.get("row", {})
        name = os.path.basename(path).replace(".pt", "")
        print(f"\n=== {name}", flush=True)
        is_dot = getattr(model, "regions", None) is not None
        r = model.regions[0] if is_dot else None
        print(f"  params {sum(p.numel() for p in model.parameters())} | "
              f"data_fp {row.get('data_fp', 'n/a')} | bpc_final "
              f"{row.get('bpc_final', 'n/a')}", flush=True)

        # Faithfulness: the same weights on the same windows must reproduce
        # bpc_final. The saved weights ARE the SWA average, which is why they
        # reproduce bpc_final and NOT the last raw marker (0.045-0.061 worse).
        got = val_bpc(model, val, starts)
        ref = row.get("bpc_final")
        curve = row.get("curve") or []
        flag = ("" if ref is None or abs(got - float(ref)) <= 0.01
                else "  <-- WARN")
        print(f"  faithfulness: recomputed {got:.4f} | bpc_final "
              f"{ref} | last raw marker "
              f"{curve[-1][1] if curve else float('nan'):.4f}{flag}",
              flush=True)

        if not is_dot:
            continue
        dot_conds = [("full", {})]
        if not dot_seen:
            for k in range(r.n_dots):
                dot_conds.append((f"drop{k}", {"ablate_dot": k}))
            for k in range(r.n_dots):
                dot_conds.append((f"only{k}", {"pool_only_dot": k}))
        dot_seen = True
        t0 = time.time()
        dots(model, val, dot_conds, device)
        print(f"  [dots done in {time.time() - t0:.0f}s]", flush=True)
        t0 = time.time()
        samples(model, val)
        print(f"  [samples done in {time.time() - t0:.0f}s]", flush=True)


if __name__ == "__main__":
    main()
