"""Offline price for the A1 copy-family ideas 1 and 2 (see ideas/A1_copy.md).

Needs a CHECKPOINT (not model-free): every price is a gate change on a frozen
base distribution `p`, so `p` is required. Runs on Kaggle CPU:

    PYTHONPATH=. ARM_VAL=... ARM_HIST_MB=4 ARM_NVAL=5000000 \
        python3 scripts/probe_idea_a1.py ckpt.pt

Order of operations is fixed by the campaign contract:
  1. FAITHFULNESS FIRST (F7): recompute the checkpoint's own bpc to 4 dp from
     the saved (SWA) weights on the protocol windows; abort on mismatch.
  2. F8 alignment: the global index row for one probe position is asserted
     against a naive recount.
  3. Parity folds (F4): every gate is fitted on one half of the 160 windows and
     scored on the other, both directions. `p` is the same checkpoint with the
     copy gate forced shut, so the comparison is the deployed 1-feature gate.

Gates priced (all on the GLOBAL k=4 pointer, frozen base):
  A   sigmoid(a + b*ext)                      <- deployed form, the comparison
  B   A + c*share + d*log2(1+n)               <- Idea 1 (follower share / count)
  B'  B + e*lp + f*lp^2                       <- Idea 2 (lp = log p(copied byte))
and the per-position ORACLE max(p_true, 1{copy right}) as the ceiling.

CAUSALITY (this is the thing a first draft got wrong): the features are built
from STRICTLY EARLIER occurrences of the context.
  n          = number of earlier occurrences of the k-gram.
  k_same     = number of earlier occurrences, EXCLUDING the pointer, whose
               follower equals the POINTER's follower. (The pointer's own
               follower is b[src+1], observed because src+1 <= t; the target
               t+1 is never read. Using b[t+1] here would have been a leak that
               reads as a spectacular gain.)
  share      = (k_same + 1) / (n + 1), the row-213 smoothing: one occurrence
               gives 0.5, not 1.0.
Idea 3 (soft global follower q) is deliberately NOT priced here: a faithful
top-2 follower statistic needs the sequential per-position build, and it is the
least certain idea. Price it against `probe_global_copy.py`'s `index_one`, which
already walks positions in order.
"""
from __future__ import annotations

import argparse
import os

import numpy as np
import torch

from models.iecnn import build_iecnn
from models.baselines import build_transformer_baseline

V = 256
T = int(os.environ.get("ARM_T", "256"))
VAL_PATH = os.environ.get("ARM_VAL", "data/toy_val.txt")
VAL_OFF = int(os.environ.get("ARM_VAL_OFF", "0"))
N_VAL = int(os.environ.get("ARM_NVAL", "5_000_000"))
VALW = int(os.environ.get("ARM_VALW", "160"))
VALSTRIDE = int(os.environ.get("ARM_VALSTRIDE", "122"))
HIST_MB = int(os.environ.get("ARM_HIST_MB", "4"))
K = int(os.environ.get("ARM_GK", "4"))
CAP = 16


# ----------------------------------------------------------------------------
def _kgram(b: np.ndarray, k: int) -> np.ndarray:
    n = b.size
    h = np.zeros(n, dtype=np.uint64)
    for j in range(k):
        h[k - 1:] |= b[j:n - k + 1 + j].astype(np.uint64) << np.uint64(8 * j)
    return h


def _run_rank(order: np.ndarray, same: np.ndarray) -> np.ndarray:
    """Rank of each element inside its run (0 for the run's first element).

    `order` is ascending in the original position inside every run (the sorts
    below are stable), so this rank IS the number of strictly earlier elements
    in the run: a causal count.
    """
    new_run = np.empty(order.size, dtype=bool)
    new_run[0] = True
    new_run[1:] = ~same
    starts = np.flatnonzero(new_run)
    return np.arange(order.size) - starts[np.cumsum(new_run) - 1]


def build_index(blob: bytes, k: int = K):
    """Causal global last-occurrence index at every position.

    Per-position arrays: ok, ext, n, k_same, copy_byte, src. Nothing at or
    after t is read by any of them.
    """
    b = np.frombuffer(blob, dtype=np.uint8)
    nn = b.size
    h = _kgram(b, k)
    vp = np.flatnonzero(np.arange(nn) >= k - 1)
    f = np.zeros(nn, dtype=np.uint8)                     # follower of each t
    f[:-1] = b[1:]
    fv = f[vp]

    hv = h[vp]
    order = np.argsort(hv, kind="stable")                # positions, by hash
    opos = vp[order]
    hs = hv[order]
    same = hs[1:] == hs[:-1]
    src = np.full(nn, -1, dtype=np.int64)
    src[opos[1:][same]] = opos[:-1][same]
    n_before = np.zeros(nn, dtype=np.int64)
    n_before[opos] = _run_rank(opos, same)

    # rank inside (hash, follower) runs: how many earlier positions share both.
    # Evaluated AT THE POINTER, not at t -- the copied byte is the pointer's
    # follower, so that is the statistic the gate needs.
    order2 = np.lexsort((fv, hv))
    opos2 = vp[order2]
    h2, f2 = hv[order2], fv[order2]
    same2 = (h2[1:] == h2[:-1]) & (f2[1:] == f2[:-1])
    rank2_at = np.zeros(nn, dtype=np.int64)
    rank2_at[opos2] = _run_rank(opos2, same2)
    k_same = np.where(src >= 0, rank2_at[np.clip(src, 0, nn - 1)], 0)

    ext = np.zeros(nn, dtype=np.int64)
    live = src >= 0
    for m in range(CAP):
        lo = k + m
        can = live.copy()
        can[:lo] = False
        tt = np.flatnonzero(can)
        if tt.size == 0:
            break
        keep = b[tt - lo] == b[src[tt].astype(np.int64) - lo]
        ext[tt[keep]] += 1
        live &= keep

    ok = src >= 0
    copy_byte = np.zeros(nn, dtype=np.uint8)
    copy_byte[ok] = b[np.clip(src[ok] + 1, 0, nn - 1)]
    del order, order2, opos, opos2, h2, f2, same2, hs, hv
    return dict(ok=ok, ext=ext, n=n_before, k_same=k_same,
                copy_byte=copy_byte, src=src)


# ----------------------------------------------------------------------------
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt")
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()
    device = torch.device(args.device)

    with open(VAL_PATH, "rb") as fh:
        fh.seek(max(0, VAL_OFF - HIST_MB * 1_000_000))
        blob = fh.read(HIST_MB * 1_000_000 + N_VAL)
    seed = len(blob) - N_VAL
    starts = [seed + w * T * VALSTRIDE for w in range(VALW)
              if seed + w * T * VALSTRIDE + T + 1 <= len(blob)]
    want = [s + i for s in starts for i in range(T)]
    npos = len(want)
    print(f"history {seed} B + val {N_VAL} B; {len(starts)}x{T} = {npos} pos",
          flush=True)

    bn = np.frombuffer(blob, dtype=np.uint8)
    wn = np.asarray(want, dtype=np.int64)
    y = torch.from_numpy(bn[np.clip(wn + 1, 0, len(blob) - 1)].copy()).to(device)

    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    build = (build_transformer_baseline if ck["kind"] == "transformer"
             else build_iecnn)
    model = build(ck["cfg"], V).to(device)
    model.load_state_dict(ck["state_dict"])
    model.eval()
    r = model.regions[0] if getattr(model, "regions", None) else None

    def forward_probs(start_list):
        rows = []
        with torch.no_grad():
            for s in start_list:
                x = torch.from_numpy(bn[s:s + T].astype(np.int64))
                rows.append(model(x.unsqueeze(0).to(device))
                            ["final_log_probs"][0].exp())
        return torch.cat(rows)

    live = forward_probs(starts)
    saved = None
    if r is not None and getattr(r, "sc_gate", None) is not None:
        saved = [r.sc_gate.detach().clone()]
        if r.sc_slope is not None:
            saved.append(r.sc_slope.detach().clone())
        r.sc_gate.data.fill_(-50.0)
        if r.sc_slope is not None:
            r.sc_slope.data.zero_()
    p = forward_probs(starts)
    if saved is not None:
        r.sc_gate.data.copy_(saved[0])
        if len(saved) > 1:
            r.sc_slope.data.copy_(saved[1])

    def bpc_of(pr):
        return float(-torch.log2(pr.gather(1, y.unsqueeze(1)).squeeze(1)
                                 .clamp_min(1e-9)).mean())

    # ---- F7 faithfulness gate ----------------------------------------------
    live_bpc, shut_bpc = bpc_of(live), bpc_of(p)
    ref = float(ck.get("bpc_final", float("nan")))
    ok_f = abs(live_bpc - ref) < 5e-5
    print(f"\nFAITHFULNESS  live {live_bpc:.4f}  bpc_final {ref:.4f}  "
          f"|d| {abs(live_bpc - ref):.4f}  {'OK' if ok_f else 'FAIL'}",
          flush=True)
    if not ok_f:
        raise SystemExit("faithfulness failed: no delta below is believed (F7)")
    print(f"  gate shut {shut_bpc:.4f}  deployed gain {shut_bpc - live_bpc:+.4f}",
          flush=True)

    # ---- index + F8 alignment ----------------------------------------------
    ix = build_index(blob, K)

    def dv(a, t=torch.float32):
        return torch.from_numpy(a).to(t).to(device)

    ok = dv(ix["ok"], torch.bool)
    ext = dv(ix["ext"])
    nb = dv(ix["n"])
    ks = dv(ix["k_same"])
    copied = torch.from_numpy(ix["copy_byte"].astype(np.int64)).to(device)
    correct = (ok & (copied == y)).to(torch.float32)
    share = (ks + 1.0) / (nb + 1.0)

    pi = 7 * T + 13
    t_abs = want[pi]
    ctx = blob[t_abs - K + 1:t_abs + 1]
    prior = [q for q in range(K - 1, t_abs - K + 1)
             if blob[q - K + 1:q + 1] == ctx]
    assert bool(ix["ok"][pi]) == bool(prior), "index validity disagrees"
    if prior:
        ptr_byte = blob[prior[-1] + 1]
        assert int(ix["copy_byte"][pi]) == ptr_byte, "pointer misaligned"
        assert int(ix["n"][pi]) == len(prior), "count disagrees with recount"
        same_f = [q for q in prior if blob[q + 1] == ptr_byte]
        assert int(ix["k_same"][pi]) == len(same_f) - 1, "share disagrees"
        e = 0
        while e < CAP:
            a_, b_ = t_abs - K - e, prior[-1] - K - e
            if a_ < 0 or b_ < 0 or blob[a_] != blob[b_]:
                break
            e += 1
        assert int(ix["ext"][pi]) == e, "extension disagrees with recount"
    print(f"F8  position {pi}: n={int(ix['n'][pi])} "
          f"k_same={int(ix['k_same'][pi])} recurrences={len(prior)}  OK",
          flush=True)

    pm = p.gather(1, y.unsqueeze(1)).squeeze(1).to(torch.float32)
    lp = p.gather(1, copied.unsqueeze(1)).squeeze(1).clamp_min(1e-9).log()
    print(f"\nGLOBAL k={K}: cover {100 * float(ok.float().mean()):.1f}%  "
          f"acc {100 * float(correct[ok].float().mean()):.1f}%", flush=True)
    for lo, hi in ((0, 0), (1, 1), (2, 3), (4, 7), (8, CAP)):
        m = ok & (ext >= lo) & (ext == lo if lo == hi else ext <= hi)
        if bool(m.any()):
            print(f"  ext[{lo}-{hi}] {100 * float(correct[m].float().mean()):.0f}%"
                  f" n={int(m.sum())}", end="", flush=True)
    print("", flush=True)
    # occupancy matters: the closed ext-cap retune reopens only if 8+ is large
    big = float((ok & (ext >= 8)).float().sum() / ok.float().sum().clamp_min(1))
    print(f"  ext>=8 share of valid firings: {100 * big:.1f}%  "
          f"(windowed reference 10.8%)", flush=True)

    folds = [torch.tensor([i for i in range(npos) if (i // T) % 2 == f])
             for f in (0, 1)]
    full = dict(ext=ext, share=share, nb=nb, lp=lp, pm=pm, ok=ok,
                correct=correct)

    def gA(d, a, b):
        g = torch.sigmoid(a + b * d["ext"]) * d["ok"].to(torch.float32)
        return -torch.log2(((1 - g) * d["pm"] + g * d["correct"])
                           .clamp_min(1e-9)).mean()

    def gB(d, a, b, c, e):
        lg = a + b * d["ext"] + c * d["share"] + e * torch.log2(1.0 + d["nb"])
        g = torch.sigmoid(lg) * d["ok"].to(torch.float32)
        return -torch.log2(((1 - g) * d["pm"] + g * d["correct"])
                           .clamp_min(1e-9)).mean()

    def gBp(d, a, b, c, e, f, h):
        lg = (a + b * d["ext"] + c * d["share"]
              + e * torch.log2(1.0 + d["nb"]) + f * d["lp"] + h * d["lp"] ** 2)
        g = torch.sigmoid(lg) * d["ok"].to(torch.float32)
        return -torch.log2(((1 - g) * d["pm"] + g * d["correct"])
                           .clamp_min(1e-9)).mean()

    def fit(fn, d, init):
        par = [torch.tensor(v, device=device, requires_grad=True) for v in init]
        opt = torch.optim.Adam(par, lr=0.05)
        for _ in range(400):
            opt.zero_grad()
            fn(d, *par).backward()
            opt.step()
        return [float(q.detach()) for q in par]

    for fi in (0, 1):
        fit_m, sc_m = folds[fi], folds[1 - fi]
        sub = {k: v[fit_m] for k, v in full.items()}
        sco = {k: v[sc_m] for k, v in full.items()}
        pa = fit(gA, sub, [-1.7, 0.3])
        pb = fit(gB, sub, [-1.7, 0.3, 0.0, 0.0])
        pbp = fit(gBp, sub, [-1.7, 0.3, 0.0, 0.0, 0.0, 0.0])
        with torch.no_grad():
            va, vb, vbp = (float(gA(sco, *pa)), float(gB(sco, *pb)),
                           float(gBp(sco, *pbp)))
        print(f"\nfold {fi} (fit {len(fit_m)} / score {len(sc_m)}):", flush=True)
        print(f"  A  ext only      {va:.4f}   a={pa[0]:+.2f} b={pa[1]:+.3f}",
              flush=True)
        print(f"  B  +share+count  {vb:.4f}   d_vs_A {vb - va:+.4f}"
              f"   c={pb[2]:+.3f} d={pb[3]:+.3f}", flush=True)
        print(f"  B' +lp+lp^2      {vbp:.4f}   d_vs_A {vbp - va:+.4f}"
              f"   d_vs_B {vbp - vb:+.4f}  e={pbp[4]:+.3f} f={pbp[5]:+.3f}",
              flush=True)
        # stratified control: does the new signal pay at FIXED extension?
        with torch.no_grad():
            for lo, hi in ((0, 1), (2, 3), (4, CAP)):
                m = sco["ok"] & (sco["ext"] >= lo) & (sco["ext"] <= hi)
                if int(m.sum()) < 200:
                    continue
                ss = {k: v[m] for k, v in sco.items()}
                print(f"    ext[{lo}-{hi}] A {float(gA(ss, *pa)):.4f}"
                      f"  B {float(gB(ss, *pb)):.4f}"
                      f"  d {float(gB(ss, *pb)) - float(gA(ss, *pa)):+.4f}",
                      flush=True)
            orc = float(-torch.log2(torch.maximum(
                pm[sc_m], correct[sc_m].to(pm.dtype)).clamp_min(1e-9)).mean())
        print(f"  per-position oracle {orc:.4f}  "
              f"(d_vs_shut {orc - shut_bpc:+.4f})", flush=True)

    print("\nKILL RULES (pre-registered): Idea 1 dies if d_vs_A < 0.004 in "
          "either fold, or if the stratified gain is < 60% of the raw gain.",
          flush=True)
    print("Idea 2 dies if d_vs_B <= 0 in either fold. A gain that appears only "
          "at ext 0-1 is the memorisation branch, not a gate win: report the "
          "train/val split of it before promoting.", flush=True)


if __name__ == "__main__":
    main()
