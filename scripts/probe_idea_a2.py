"""A2 compute-cost probe -- the measurements the A2 cost model depends on.

Requirements class: MODEL-FREE / NEEDS-GPU.

  PYTHONPATH=. python3 scripts/probe_idea_a2.py            # shape-exact microbenches
  PYTHONPATH=. python3 scripts/probe_idea_a2.py --full     # + real arm, one step fp32/fp16
  PYTHONPATH=. python3 scripts/probe_idea_a2.py --full --profile   # + op table

The microbenches use the *exact* shapes and dtypes of the A2 arm
(B=32, T=256, d=128, head_post=512 x 5 blocks, V=256) and report median
CUDA-event time for forward and forward+backward:

  1. post-MLP stack            fp32 vs fp16 autocast, with implied TFLOP/s
  2. one full [B,T,V] pass     the conversion unit for "how many passes is a ms"
  3. copy mixture              current dense one-hot vs log-space scatter
  4. double softmax            cross_entropy(log-probs) vs nll_loss

`--full` additionally builds the arm named by --arm (default sc3g4) through
scripts/ab_small.py, compiles it the way the runner does, and times a real
fwd+bwd step fp32 vs fp16 autocast. `--profile` adds a torch.profiler op table
so the per-component split in ideas/A2_compute.md can be checked rather than
derived. Nothing is trained; no checkpoint or corpus is required for the
microbenches, and --full reuses the runner's own data/env exactly as-is.

CPU is a fallback only: without CUDA there are no CUDA events and the numbers
are launch-dominated, so the script prints a warning and labels them indicative.
"""
from __future__ import annotations

import argparse
import statistics
import sys
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

# ---- arm shapes (must match ideas/A2_compute.md) --------------------------
B, T, V = 32, 256, 256
D, W, NBLK = 128, 512, 5
ROWS = B * T


def _dev():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _sync(dev):
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)


def bench(fn, iters=20, warm=5, dev=None):
    """Median ms per call, CUDA events when available."""
    dev = dev or _dev()
    for _ in range(warm):
        fn()
    _sync(dev)
    ts = []
    if dev.type == "cuda":
        s, e = torch.cuda.Event(True), torch.cuda.Event(True)
        for _ in range(iters):
            s.record()
            fn()
            e.record()
            _sync(dev)
            ts.append(s.elapsed_time(e))
    else:
        for _ in range(iters):
            t0 = time.perf_counter()
            fn()
            _sync(dev)
            ts.append((time.perf_counter() - t0) * 1e3)
    return statistics.median(ts)


class PostStack(nn.Module):
    """The arm's post-MLP: 5 x (LN -> W1(d,w) -> gelu -> W2(w,d) -> residual)."""

    def __init__(self, d=D, w=W, n=NBLK):
        super().__init__()
        self.blocks = nn.ModuleList()
        for _ in range(n):
            self.blocks.append(nn.ModuleDict({
                "ln": nn.LayerNorm(d),
                "w1": nn.Linear(d, w),
                "w2": nn.Linear(w, d),
            }))

    def forward(self, h):
        for blk in self.blocks:
            h = h + blk["w2"](F.gelu(blk["w1"](blk["ln"](h))))
        return h


def _post_case(dev, fp16):
    m = PostStack().to(dev)
    h0 = torch.randn(ROWS, D, device=dev)
    y = torch.randn(ROWS, D, device=dev)

    def fwd():
        if fp16:
            with torch.autocast("cuda", dtype=torch.float16):
                out = m(h0)
        else:
            out = m(h0)
        return out

    def step():
        for p in m.parameters():
            p.grad = None
        if fp16:
            with torch.autocast("cuda", dtype=torch.float16):
                out = m(h0)
            loss = F.mse_loss(out.float(), y)
        else:
            out = m(h0)
            loss = F.mse_loss(out, y)
        loss.backward()

    return fwd, step, m


def _mix_case(dev):
    """Current dense copy mixture vs the log-space scatter rewrite."""
    logp0 = F.log_softmax(torch.randn(ROWS, V, device=dev), dim=-1)
    g0 = torch.rand(ROWS, 1, device=dev)
    cb0 = torch.randint(0, V, (ROWS,), device=dev)
    y = torch.randint(0, V, (ROWS,), device=dev)

    def dense_step():
        p = logp0.detach().requires_grad_(True)
        g = g0.detach().requires_grad_(True)
        p_ = p.exp()
        q = F.one_hot(cb0, V).to(p_.dtype)          # [B*T,V] int64 -> fp32
        mix = ((1 - g) * p_ + g * q).clamp_min(1e-9)
        F.nll_loss(mix.log(), y).backward()

    def logspace_step():
        lp = logp0.detach().requires_grad_(True)
        g = g0.detach().requires_grad_(True)
        base = lp + torch.log1p(-g)
        idx = cb0.unsqueeze(-1)
        tgt = torch.logaddexp(base.gather(1, idx),
                              torch.log(g.clamp_min(1e-12)))
        out = base.scatter(1, idx, tgt)
        F.nll_loss(out, y).backward()

    return dense_step, logspace_step


def _loss_case(dev):
    logp0 = F.log_softmax(torch.randn(ROWS, V, device=dev), dim=-1)
    y = torch.randint(0, V, (ROWS,), device=dev)

    def ce():
        lp = logp0.detach().requires_grad_(True)
        F.cross_entropy(lp, y).backward()

    def nll():
        lp = logp0.detach().requires_grad_(True)
        F.nll_loss(lp, y).backward()

    return ce, nll


def microbench(dev):
    print(f"device {torch.cuda.get_device_name(0) if dev.type == 'cuda' else 'CPU'}"
          f"  torch {torch.__version__}")
    if dev.type != "cuda":
        print("WARNING: no CUDA -- CUDA events unavailable; CPU timings are "
              "launch-dominated and indicative only.\n")

    # (2) one full [B,T,V] fwd+bwd pass: the conversion unit.
    x0 = torch.randn(ROWS, V, device=dev)
    w0 = torch.randn(ROWS, V, device=dev)

    def one_pass():
        x = x0.detach().requires_grad_(True)
        (x * w0).sum().backward()

    pass_ms = bench(one_pass, dev=dev)
    print(f"[unit] one [B,T,V]={ROWS}x{V} fp32 fwd+bwd pass: {pass_ms:.3f} ms")

    # (1) post-MLP, fp32 vs fp16.
    fms, sms = {}, {}
    for fp16 in (False, True):
        if fp16 and dev.type != "cuda":
            continue
        fwd, step, m = _post_case(dev, fp16)
        fms[fp16] = bench(fwd, dev=dev)
        sms[fp16] = bench(step, dev=dev)
        # fwd FLOPs = 2 * NBLK * 2*d*w * rows
        gf = 2 * NBLK * 2 * D * W * ROWS / 1e9
        tag = "fp16" if fp16 else "fp32"
        print(f"[post] {tag}: fwd {fms[fp16]:.3f} ms ({gf / fms[fp16] / 1e3:.2f} "
              f"TFLOP/s)  fwd+bwd {sms[fp16]:.3f} ms ({3 * gf / sms[fp16] / 1e3:.2f} "
              f"TFLOP/s-equiv)")
    if True in sms and False in sms:
        print(f"[post] fp16 speedup fwd+bwd: {sms[False] / sms[True]:.2f}x "
              f"(saves {sms[False] - sms[True]:.3f} ms/step)")

    # (3) copy mixture.
    dense_step, logspace_step = _mix_case(dev)
    dms = bench(dense_step, dev=dev)
    lms = bench(logspace_step, dev=dev)
    print(f"[copy] dense one-hot {dms:.3f} ms  log-space scatter {lms:.3f} ms  "
          f"save {dms - lms:.3f} ms ({100 * (dms - lms) / dms:.1f}%)")

    # (4) double softmax.
    ce, nll = _loss_case(dev)
    cms = bench(ce, dev=dev)
    nms = bench(nll, dev=dev)
    print(f"[loss] cross_entropy(log-probs) {cms:.3f} ms  nll_loss {nms:.3f} ms  "
          f"save {cms - nms:.3f} ms ({100 * (cms - nms) / cms:.1f}%)")

    # Projection into the 24.8 ms sc3g4 step.
    print("\nprojection @ 24.8 ms/step:")
    if False in sms:
        print(f"  post-MLP fp32 fwd+bwd = {100 * sms[False] / 24.8:.1f}% of clock")
        if True in sms:
            print(f"  post-MLP fp16 fwd+bwd = {100 * sms[True] / 24.8:.1f}% of clock")
    print(f"  copy save = {100 * (dms - lms) / 24.8:.1f}% of clock; "
          f"loss save = {100 * (cms - nms) / 24.8:.1f}% of clock")


def full_arm(dev, arm, profile):
    """Time a real compiled arm step, fp32 vs fp16, and optionally profile it."""
    try:
        from scripts import ab_small as H
    except Exception as exc:  # noqa: BLE001 - importing the runner needs its env
        print(f"--full skipped: cannot import scripts.ab_small ({exc}). "
              "Run it on the GPU runner with the same env as a session.")
        return
    if arm not in H.ARMS:
        print(f"--full skipped: arm {arm!r} not in ARM registry")
        return
    cfg = H.ARMS[arm][1]()
    H.GC = H._gcopy_for(cfg) if hasattr(H, "_gcopy_for") else None
    model = H.build_iecnn(cfg, H.V).to(dev)
    model = torch.compile(model)
    b = next(H.batches(0))
    x, y = b[0], b[1]
    copy = b[2] if len(b) > 2 else None
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)

    def step(fp16):
        scaler = torch.amp.GradScaler("cuda", enabled=fp16)
        opt.zero_grad(set_to_none=True)
        if fp16:
            with torch.autocast("cuda", dtype=torch.float16):
                out = model(x, copy=copy)
                loss = F.cross_entropy(out["final_log_probs"].reshape(-1, H.V),
                                       y.reshape(-1))
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
        else:
            out = model(x, copy=copy)
            loss = F.cross_entropy(out["final_log_probs"].reshape(-1, H.V),
                                   y.reshape(-1))
            loss.backward()
            opt.step()
        return out, loss

    # compile warmup outside the measurement, as the runner does
    for _ in range(10):
        step(False)
    fp32_ms = bench(lambda: step(False), iters=20, warm=2, dev=dev)
    print(f"[full] {arm} fp32 step {fp32_ms:.3f} ms")
    fp16_ms = None
    if dev.type == "cuda":
        try:
            for _ in range(5):
                step(True)
            fp16_ms = bench(lambda: step(True), iters=20, warm=2, dev=dev)
            print(f"[full] {arm} fp16 step {fp16_ms:.3f} ms  "
                  f"({100 * (fp32_ms - fp16_ms) / fp32_ms:.1f}% faster)")
        except Exception as exc:  # noqa: BLE001 - report, keep fp32 number
            print(f"[full] fp16 step failed: {type(exc).__name__}: {exc}")

    if not profile:
        return
    acts = 5
    with torch.profiler.profile(
            activities=[torch.profiler.ProfilerActivity.CPU,
                        torch.profiler.ProfilerActivity.CUDA]) as prof:
        for _ in range(acts):
            step(False)
    print(prof.key_averages().table(sort_by="cuda_time_total", row_limit=25))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--full", action="store_true",
                    help="also time one real compiled arm step (needs runner env)")
    ap.add_argument("--profile", action="store_true",
                    help="with --full: print a torch.profiler op table")
    ap.add_argument("--arm", default="iecnn-n3-x5-p1-ln-decay-d128-w512-rr2-c-sc3g4")
    args = ap.parse_args(argv)

    dev = _dev()
    microbench(dev)
    if args.full:
        full_arm(dev, args.arm, args.profile)
    return 0


if __name__ == "__main__":
    sys.exit(main())
