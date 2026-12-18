"""UBM-aware diagnostics for the clean IECNN lane.

`run()` loads a clean checkpoint, walks the validation text in the *same*
non-overlapping window order and with the same `max_chars` expansion-length
accounting as `train.evaluate.evaluate_bpc*`, and reports:

  * full-slice final / per-pass / per-dot-logit bpc;
  * routing means, variances, entropies and effective dot count;
  * pairwise dot-state cosine similarity and state covariance spectra
    (participation ratio / rank), per dot and over the concatenated state;
  * per-dot read distance entropy, expected/argmax distance and pairwise
    read JS divergence (handles independent per-dot keys/queries, window
    modes/bands, and standard/exact global reads);
  * drop-one, alone-through-pool, per-position oracle and routing headroom;
  * uniform, time-shuffled and dot-shuffled pool-weight controls.

All speed-critical tensor work happens on the model's device; the report is
JSON-serializable.  PyTorch is imported lazily so the module (and the pure
math in `diagnostics.clean_metrics`) can be imported on a torch-free host.
"""
from __future__ import annotations

import argparse
import json
import math
import contextlib
from pathlib import Path

from diagnostics.clean_metrics import (
    counted_token_prefix,
    eigenvalue_summary,
    equal_length_batches,
    pairwise_cosine,
    routing_summary_from_moments,
    sample_indices,
)


def _round_number(x, ndigits: int = 6):
    if isinstance(x, bool) or x is None:
        return x
    if isinstance(x, int):
        return x
    if isinstance(x, float):
        if not math.isfinite(x):
            return None
        return round(x, ndigits)
    return x


def _round_nested(obj, ndigits: int = 6):
    if isinstance(obj, dict):
        return {k: _round_nested(v, ndigits) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_round_nested(v, ndigits) for v in obj]
    return _round_number(obj, ndigits)


def _resolve_text(config: dict, text: str | None, text_file: str | None) -> str:
    if text is not None:
        return text
    path = text_file or config.get("data", {}).get("val_file", "data/val.txt")
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(
            f"validation text '{p}' not found; pass text_file= or prepare the "
            "corpus first (data.prepare.prepare_all)")
    return p.read_text(encoding="utf-8")


def _build_batches(ids, expand_len, context: int, batch_size: int,
                   max_chars: int | None):
    """Window plan identical to train.evaluate's ordered eval accounting.

    Returns (batches, n_counted, n_chars).  Each batch is
    (xs, ys, L, take, n_rows, ntok).  `take` trims the batch to the counted
    prefix when max_chars cuts mid-window.
    """
    n_counted = counted_token_prefix(expand_len[1:], max_chars)
    if n_counted <= 0:
        raise ValueError("evaluation produced zero characters")
    starts = list(range(0, len(ids) - 1, context))
    batches = []
    remaining = n_counted
    for group in equal_length_batches(starts, ids, context, batch_size):
        L = min(context, len(ids) - group[0] - 1)
        n_rows = len(group)
        ntok = n_rows * L
        take = min(ntok, remaining)
        xs = [ids[s:s + L] for s in group]
        ys = [ids[s + 1:s + 1 + L] for s in group]
        batches.append((xs, ys, L, take, n_rows, ntok))
        remaining -= take
        if remaining <= 0:
            break
    n_chars = int(sum(int(v) for v in expand_len[1:1 + n_counted]))
    return batches, n_counted, n_chars


def _read_geometry_issues(region) -> list[str]:
    """Return reasons the read-distance report would mislabel the model.

    Kept torch-free and attribute-based so it can be unit-tested with a tiny
    stand-in object.  The clean baseline exercises none of these paths, but a
    diagnostic must refuse to invent numbers for read variants it does not
    model exactly.
    """
    issues: list[str] = []
    if getattr(region, "interleave", False):
        issues.append(
            "interleave=True: rows are refined between passes, so the "
            "per-pass read rows cannot be reconstructed from the region input")
    dots = getattr(region, "dots", None)
    if dots is None:
        issues.append("region has no dot population")
        return issues
    if int(getattr(dots, "read_heads", 1)) > 1:
        issues.append(
            "read_heads>1: the read is a mixture of per-head distributions, "
            "not one softmax over the window")
    read_mode = str(getattr(dots, "read_mode", "soft"))
    if read_mode != "soft":
        issues.append(
            f"read_mode={read_mode!r}: the actual read is hard/secluded, not "
            "the soft window distribution")
    return issues


def _read_window_scores(reg, rows, pass_idx: int):
    """Mirror Region/Dot read for one pass; returns (probs, offsets, meta).

    `probs` is the window-slot attention [B, T, N, w].  `rows` are the rows
    entering the region.  Projection/query inputs mirror the actual model:
    `_forward_prob` has no read_ln; `_forward_hidden` applies read_ln to the
    global projections and the content-query term, while its window-only path
    still builds windows from the unnormalised input rows.
    """
    import math as _m
    import torch
    import torch.nn.functional as F
    from models.dot import _q_add_bcast

    dots = reg.dots
    device = rows.device
    r_q = rows
    if getattr(reg, "read_ln", None) is not None:
        r_q = reg.read_ln(rows)
    k_all = v_all = None
    if getattr(reg, "global_read", False):
        k_all, v_all = reg._full_kv(r_q)
        r_win = r_q
    else:
        # Mirror _forward_hidden/_forward_prob: when global_read is off the
        # window memory is projected from the rows passed to the region (the
        # hidden path's read_ln only feeds global projections and q_add).
        r_win = rows
    wind_k, _wind_v, valid = reg._window_memory(r_win, device, pass_idx,
                                                k_all, v_all)
    b, t, w = wind_k.shape[0], wind_k.shape[1], wind_k.shape[2]
    n = dots.N
    q0 = dots._sel(pass_idx, dots.q)                         # [N, d_q]
    qa = reg._query_add(r_q)
    if dots.dynamic_query:
        # Region forwards pass the same initial state to every pass.
        state = dots.initial_state((b, t))
        q_dyn = (q0.view(1, 1, n, dots.d_q)
                 + torch.einsum("btnd,ndj->btnj", state,
                                dots._sel(pass_idx, dots.u_q)))
        if wind_k.dim() == 5:
            scores = torch.einsum("btwnj,btnj->btnw", wind_k, q_dyn)
        else:
            scores = torch.einsum("btwj,btnj->btnw", wind_k, q_dyn)
    elif qa is not None:
        qv = q0.view(1, 1, n, dots.d_q) + _q_add_bcast(
            qa, b, t, n, dots.d_q)
        if wind_k.dim() == 5:
            scores = torch.einsum("btwnj,btnj->btnw", wind_k, qv)
        else:
            scores = torch.einsum("btwj,btnj->btnw", wind_k, qv)
    elif wind_k.dim() == 5:
        scores = torch.einsum("btwnj,nj->btnw", wind_k, q0)
    else:
        scores = torch.einsum("btwj,nj->btnw", wind_k, q0)
    scores = scores / _m.sqrt(dots.d_q)
    if getattr(dots, "d_bias", None) is not None:
        scores = scores + dots._sel(pass_idx, dots.d_bias).view(1, 1, n, w)
    if valid is not None:
        scores = scores.masked_fill(~valid[None, :, None, :], float("-inf"))
    if getattr(dots, "no_lag0", False) and w > 1:
        scores = scores.masked_fill(
            torch.arange(w, device=device) == w - 1, float("-inf"))
    probs = torch.nan_to_num(F.softmax(scores, dim=-1), nan=0.0)
    offs = reg._window_offsets(device, pass_idx)
    meta = {"k_all": k_all, "q0": q0, "qa": qa, "r": rows, "dots": dots}
    return probs, offs, meta


def _read_distance_probs(reg, rows, pass_idx: int):
    """Distance-binned read distributions [B, T, N, D] for one pass.

    The window read is always included.  A causal global read (the ordinary
    prefix read, or global_exact) is mixed in with the learned sigmoid gate
    and mapped onto the same distance axis.  Experimental global kernels
    (`global_linear`, decayed global reads) are not silently approximated:
    their window branch is reported and `global_read_included` is False.
    """
    import torch
    import torch.nn.functional as F

    dots = reg.dots
    device = rows.device
    p_win, offs, meta = _read_window_scores(reg, rows, pass_idx)
    b, t, n, w = p_win.shape
    # window slots live at these distances; invalid slots already have p=0
    dist = (-offs).clamp_min(0).long()
    max_dist = int(dist.max().item()) if w else 0
    D = max(t, max_dist + 1, 1)
    dprobs = torch.zeros(b, t, n, D, device=p_win.device, dtype=p_win.dtype)
    dprobs.scatter_add_(
        -1, dist.view(1, 1, 1, w).expand(b, t, n, w), p_win)

    meta_out = {
        "window_mode": getattr(reg, "window_mode", "contiguous"),
        "global_read": bool(getattr(reg, "global_read", False)),
        "global_read_included": False,
        "global_read_kind": None,
        "global_read_issue": None,
        "global_mix": None,
    }
    if not getattr(reg, "global_read", False):
        return dprobs, meta_out

    g_row = (dots.g_glob[pass_idx]
             if getattr(dots, "read_schedule", "mix") == "split"
             else dots._sel(pass_idx, dots.g_glob))
    mix = torch.sigmoid(g_row).view(1, 1, n, 1)             # [1,1,N,1]
    meta_out["global_mix"] = mix.view(-1).detach().float().cpu().tolist()
    # Only the standard prefix softmax and exact causal softmax map cleanly
    # onto a per-position distance distribution here. Linear-attention and
    # decayed/mixed global kernels are flagged instead of mislabelled.
    if getattr(dots, "gla", False):
        meta_out["global_read_issue"] = (
            "gla=True: content-addressed linear attention is not a per-"
            "distance softmax; window branch only")
        return dprobs, meta_out
    if getattr(dots, "g_decay", None) is not None:
        meta_out["global_read_issue"] = (
            "global decay/mix is not a static distance distribution; "
            "window branch only")
        return dprobs, meta_out

    k_all = meta["k_all"]
    if k_all is None:
        meta_out["global_read_issue"] = "global keys missing"
        return dprobs, meta_out
    q0 = meta["q0"]
    qa = meta["qa"]
    b, t = dprobs.shape[0], dprobs.shape[1]
    idx = torch.arange(t, device=device)
    causal = idx[None, :] <= idx[:, None]                    # [T, S]
    exact = bool(getattr(dots, "global_exact", False))
    if exact:
        # _global_ctx_exact supports shared keys only and uses q0 + q_add.
        if k_all.dim() != 3:
            meta_out["global_read_issue"] = (
                "global_exact with per-dot keys is unsupported by the model; "
                "window branch only")
            return dprobs, meta_out
        if qa is not None:
            from models.dot import _q_add_bcast
            qv = (q0.view(1, 1, n, dots.d_q)
                  + _q_add_bcast(qa, b, t, n, dots.d_q))
        else:
            qv = q0.view(1, 1, n, dots.d_q).expand(b, t, n, dots.d_q)
        sc = torch.einsum("btnd,bsd->btns", qv, k_all)
        sc = sc / math.sqrt(dots.d_q)
        sc = sc.masked_fill(~causal[None, :, None, :], float("-inf"))
        gprobs = torch.nan_to_num(F.softmax(sc, dim=-1), nan=0.0)
        meta_out["global_read_kind"] = "exact"
    else:
        # The ordinary prefix-sum read ignores q_add (static query q0).
        # Per-dot keys score [B,S,N] against each dot's static query; shared
        # keys score [B,S,N] via full_k @ q0.T.  Causal softmax over s gives
        # exactly the prefix-normalised cumsum read.
        if k_all.dim() == 4:
            sc = torch.einsum("bsnd,nd->bsn", k_all, q0)
        elif k_all.dim() == 3:
            sc = torch.matmul(k_all, q0.t())                 # [B,S,N]
        else:
            meta_out["global_read_issue"] = (
                f"unexpected global key rank {k_all.dim()}; window branch only")
            return dprobs, meta_out
        sc = sc / math.sqrt(dots.d_q)
        sc = sc.permute(0, 2, 1).unsqueeze(1)                # [B,1,N,S]
        sc = sc.expand(b, t, n, sc.shape[-1])
        sc = sc.masked_fill(~causal[None, :, None, :], float("-inf"))
        gprobs = torch.nan_to_num(F.softmax(sc, dim=-1), nan=0.0)
        meta_out["global_read_kind"] = "prefix"
    # Map global source s to distance d = t - s, one t at a time.  This
    # path only runs for global-read configs; clean baselines use windows.
    for ti in range(t):
        gp = gprobs[:, ti, :, :ti + 1].flip(-1)              # d=0..ti
        m_ = mix.view(1, n, 1)
        dprobs[:, ti, :, :ti + 1] = (
            (1.0 - m_) * dprobs[:, ti, :, :ti + 1] + m_ * gp)
    meta_out["global_read_included"] = True
    return dprobs, meta_out


def _pairwise_js_batch(p, eps: float = 1e-12):
    """Per-position pairwise JS divergence for probs [P, N, w]."""
    import torch

    n = p.shape[1]
    out = torch.zeros(n, n, device=p.device, dtype=p.dtype)
    pc = p.clamp_min(eps)
    logp = pc.log()
    for a in range(n):
        pa = pc[:, a, :]
        la = logp[:, a, :]
        for b in range(a + 1, n):
            pb = pc[:, b, :]
            lb = logp[:, b, :]
            m = 0.5 * (pa + pb)
            logm = m.clamp_min(eps).log()
            js = (0.5 * (pa * (la - logm)).sum(-1)
                  + 0.5 * (pb * (lb - logm)).sum(-1))
            mean = js.clamp_min(0.0).mean()
            out[a, b] = out[b, a] = mean
    return out


@contextlib.contextmanager
def _weight_control(model, mode: str, seed: int = 0):
    """Temporarily replace pool weights with a diagnostic control.

    mode: "uniform" | "shuffle_t" | "shuffle_n".  Works for both the prob
    consensus path and the shared-hidden-head gate, and restores every
    patched method/hook on exit (including on exceptions).
    """
    if mode not in ("uniform", "shuffle_t", "shuffle_n"):
        raise ValueError(f"unknown weight control {mode!r}")
    import torch
    from models import consensus

    saved = []
    gen = torch.Generator(device="cpu").manual_seed(int(seed))

    def _patch_region(region):
        n = int(region.n_dots)
        perm_cpu = torch.randperm(n, generator=gen)
        state = {"flat_perm": None, "offsets": {}}

        def _pre_hook(_mod, args, kwargs, _state=state):
            rows = args[0] if args else kwargs.get("rows")
            if rows is None:
                return
            b, t = int(rows.shape[0]), int(rows.shape[1])
            _state["offsets"] = {}
            if mode == "shuffle_t":
                _state["flat_perm"] = torch.arange(
                    b * t, device=rows.device).view(b, t).flip(1).reshape(-1)

        handle = region.register_forward_pre_hook(_pre_hook, with_kwargs=True)

        def _transform_hidden(w):
            if mode == "uniform":
                return torch.full_like(w, 1.0 / n)
            if mode == "shuffle_n":
                return w.index_select(-1, perm_cpu.to(w.device))
            return w.flip(1)

        if getattr(region, "head_mode", "prob") == "hidden":
            attr = "_pass_hidden"
            orig = getattr(region, attr)
            had_instance = attr in region.__dict__

            def hidden_wrapper(gamma_c, trust_term_c, trust_prev_c, dot_mask,
                               tau_p, floor, _orig=orig):
                tr, w = _orig(gamma_c, trust_term_c, trust_prev_c,
                              dot_mask, tau_p, floor)
                return tr, _transform_hidden(w)

            region._pass_hidden = hidden_wrapper
        else:
            attr = "_pass_consensus"
            orig = getattr(region, attr)
            had_instance = attr in region.__dict__

            def prob_wrapper(log_pi_c, gamma_c, trust_term_c, trust_prev_c,
                             state_c, err_c, w_prev_c, log_b_prev_c,
                             dot_mask, p, tau_p, hard_mode, floor,
                             ablate_dot=-1, pool_only_dot=-1,
                             _orig=orig):
                tr, w, lb, v_out, err_next = _orig(
                    log_pi_c, gamma_c, trust_term_c, trust_prev_c,
                    state_c, err_c, w_prev_c, log_b_prev_c, dot_mask,
                    p, tau_p, hard_mode, floor,
                    ablate_dot=ablate_dot, pool_only_dot=pool_only_dot)
                if mode == "uniform":
                    w_new = torch.full_like(w, 1.0 / n)
                elif mode == "shuffle_n":
                    w_new = w.index_select(-1, perm_cpu.to(w.device))
                else:
                    # prob consensus sees [chunk_rows, N] in flattened B*T
                    # order; map rows through the within-window time flip.
                    if w.dim() != 2:
                        w_new = w.flip(1)
                    else:
                        c = int(w.shape[0])
                        fp = state.get("flat_perm")
                        if fp is None:
                            raise RuntimeError(
                                "weight control shuffle_t saw no rows")
                        off = int(state["offsets"].get(int(p), 0))
                        sel = fp[off:off + c]
                        state["offsets"][int(p)] = off + c
                        w_new = w.index_select(0, sel)
                if region.pooling == "mixture":
                    pi = log_pi_c.exp()
                    b_mix = consensus.pool_mixture(pi, w_new)
                    lb_new = (b_mix / b_mix.sum(-1, keepdim=True)
                              .clamp_min(1e-12)).clamp_min(1e-12).log()
                else:
                    lb_new = consensus.pool_log_linear(log_pi_c, w_new)
                return tr, w_new, lb_new, v_out, err_next

            region._pass_consensus = prob_wrapper
        saved.append((region, attr, orig, had_instance, handle))

    for region in model.regions:
        _patch_region(region)

    try:
        yield
    finally:
        for region, attr, orig, had_instance, handle in reversed(saved):
            try:
                handle.remove()
            except Exception:
                pass
            if had_instance:
                setattr(region, attr, orig)
            else:
                try:
                    delattr(region, attr)
                except AttributeError:
                    pass

def _single_variant_nll(model, batches, device, tau0: float,
                        *, ablate_dot: int = -1, pool_only_dot: int = -1):
    """Per-position nats on the counted prefix for one model variant."""
    import torch

    out_chunks = []
    with torch.no_grad():
        for xs, ys, L, take, _n_rows, _ntok in batches:
            x = torch.tensor(xs, dtype=torch.long, device=device)
            y = torch.tensor(ys, dtype=torch.long, device=device)
            out = model(x, tau0=tau0, ablate_dot=ablate_dot,
                        pool_only_dot=pool_only_dot)
            logp = out["final_log_probs"]
            nll = -logp.gather(2, y.unsqueeze(2)).squeeze(2).reshape(-1)
            out_chunks.append(nll[:take].detach().float().cpu())
    return torch.cat(out_chunks) if out_chunks else torch.zeros(0)


def _bpc_from_pos_nll(nll_cpu, n_chars: int) -> float:
    return float(nll_cpu.sum().item()) / (math.log(2) * n_chars)


def _dot_read_metrics(region, rows, pass_idx: int, take: int,
                      accumulators):
    """Accumulate read geometry for one batch/pass into accumulators."""
    import torch

    dprobs, meta = _read_distance_probs(region, rows, pass_idx)
    b, t, n, D = dprobs.shape
    p = dprobs.reshape(b * t, n, D)[:take].float()
    acc = accumulators[pass_idx]
    dist = torch.arange(D, device=p.device, dtype=p.dtype).view(1, 1, D)
    pc = p.clamp_min(1e-12)
    ent = -(pc.log() * p).sum(-1)                           # [P, N]
    acc["entropy"] += ent.sum(0).detach().cpu()
    acc["dist_back"] += (p * dist).sum(-1).sum(0).detach().cpu()
    arg = p.argmax(-1)
    arg_dist = torch.gather(dist.expand(p.shape[0], n, D), 2,
                            arg.unsqueeze(-1)).squeeze(-1)
    acc["argmax_dist"] += arg_dist.sum(0).detach().cpu()
    acc["frac_d0"] += (arg == 0).float().sum(0).detach().cpu()
    acc["js"] += _pairwise_js_batch(p).detach().float().cpu()
    acc["count"] += int(p.shape[0])
    acc["distance_bins"] = max(int(acc["distance_bins"]), int(D))
    if acc.get("meta") is None:
        acc["meta"] = meta


def _spectrum_from_torch(torch, rows, rank_tol: float = 1e-6):
    """Covariance spectrum summary using torch's symmetric eigensolver."""
    x = rows.float()
    m, d = int(x.shape[0]), int(x.shape[1])
    if m == 0 or d == 0:
        return {"participation_ratio": 0.0, "rank": 0,
                "top1_fraction": 0.0, "top_eigenvalue": 0.0,
                "dim": d, "n_rows": m}
    x = x - x.mean(0, keepdim=True)
    if m <= 1:
        ev = [0.0]
    elif m < d:
        gram = (x @ x.t()) / max(m - 1, 1)
        ev = torch.linalg.eigvalsh(gram).clamp_min(0.0).cpu().tolist()
    else:
        cov = (x.t() @ x) / max(m - 1, 1)
        ev = torch.linalg.eigvalsh(cov).clamp_min(0.0).cpu().tolist()
    out = eigenvalue_summary(ev, rank_tol=rank_tol)
    out["dim"] = d
    out["n_rows"] = m
    return out


def run(checkpoint_path, config_path=None, out_dir=None, *,
        vocab=None, text=None, text_file=None, max_chars: int | None = None,
        seq_len: int | None = None, prepared=None, device: str = "cpu",
        spectrum_rows: int = 512, do_ablation: bool = True,
        do_controls: bool = True, control_seed: int = 0,
        save_name: str | None = "clean_diagnostics") -> dict:
    """Run the clean-lane diagnostics report on one checkpoint."""
    import torch
    from diagnostics.common import load_run
    from train.evaluate import EVAL_BATCH, prepare_text
    from UBM.tokenizer import fingerprint

    r = load_run(checkpoint_path, config_path, vocab)
    model, config, ubm = r["model"], r["config"], r["ubm"]
    tau0, best_step = float(r["tau0"]), int(r["best_step"])
    dev = torch.device(device)
    model.to(dev)
    model.eval()

    txt = _resolve_text(config, text, text_file)
    if prepared is None:
        prepared = prepare_text(ubm, txt)
    ids, expand_len = prepared
    if len(ids) < 2:
        raise ValueError("clean diagnostics need at least two UBM tokens")
    context = int(seq_len or config.get("data", {}).get("seq_len", 256)
                  or getattr(model, "context_length", 256) or 256)
    batches, n_counted, n_chars = _build_batches(
        ids, expand_len, context, EVAL_BATCH, max_chars)
    denom = math.log(2) * n_chars

    if not hasattr(model, "regions"):
        raise TypeError("clean_lane diagnostics require an IECNN model")
    last_region = model.regions[-1]
    n_dots = int(last_region.n_dots)
    n_passes = max(1, int(getattr(last_region, "n_passes", 1)))
    read_geometry_issues = _read_geometry_issues(last_region)

    # ---- base streaming collection --------------------------------------
    sample_targets = sample_indices(n_counted, int(spectrum_rows))
    sample_targets = set(sample_targets) if sample_targets else set()
    sample_states = []
    final_nll_sum = 0.0
    pass_nll_sums = None
    pass_nll_present = None
    dot_nll_sums = None
    routing_acc = {
        "n": 0,
        "sum_w": torch.zeros(n_dots, dtype=torch.float64),
        "sum_w_sq": torch.zeros(n_dots, dtype=torch.float64),
        "entropy": 0.0,
        "eff_pos": 0.0,
    }
    state_gram = torch.zeros(n_dots, n_dots, dtype=torch.float64)
    state_norm_sum = 0.0
    state_count = 0
    state_dim = None
    read_acc = {}
    captured_rows = []

    def _capture(_mod, args, kwargs):
        rows = args[0] if args else kwargs.get("rows")
        if rows is not None:
            captured_rows.append(rows.detach())

    hook = last_region.register_forward_pre_hook(_capture, with_kwargs=True)
    base_nll_chunks = []
    pos_seen = 0
    try:
        with torch.no_grad():
            for xs, ys, L, take, _n_rows, _ntok in batches:
                x = torch.tensor(xs, dtype=torch.long, device=dev)
                y = torch.tensor(ys, dtype=torch.long, device=dev)
                captured_rows.clear()
                out = model(x, tau0=tau0, floor=0.0)
                rows = captured_rows[-1] if captured_rows else None
                final_logp = out["final_log_probs"]
                nll_final = -final_logp.gather(
                    2, y.unsqueeze(2)).squeeze(2).reshape(-1)
                final_nll_sum += float(nll_final[:take].sum().item())
                if do_ablation:
                    base_nll_chunks.append(
                        nll_final[:take].detach().float().cpu())

                pp = out.get("per_pass_last_region") or []
                if pass_nll_sums is None:
                    pass_nll_sums = [0.0] * len(pp)
                    pass_nll_present = [False] * len(pp)
                for pi, entry in enumerate(pp):
                    log_b = entry.get("log_b")
                    if log_b is None:
                        continue
                    nb = -log_b.gather(2, y.unsqueeze(2)).squeeze(2).reshape(-1)
                    pass_nll_sums[pi] += float(nb[:take].sum().item())
                    pass_nll_present[pi] = True

                last = pp[-1] if pp else None
                if last is not None:
                    log_pi = last.get("log_pi")
                    if log_pi is not None:
                        if dot_nll_sums is None:
                            dot_nll_sums = [0.0] * n_dots
                        idx = y.unsqueeze(-1).unsqueeze(-1).expand(
                            y.shape[0], y.shape[1], n_dots, 1)
                        dn = -log_pi.gather(-1, idx).squeeze(-1).reshape(
                            -1, n_dots)[:take]
                        sums = dn.float().sum(0).detach().cpu().tolist()
                        for k in range(n_dots):
                            dot_nll_sums[k] += float(sums[k])

                    w = last.get("weights")
                    if w is not None:
                        wf = w.reshape(-1, n_dots)[:take].float()
                        wd = wf.double()
                        routing_acc["sum_w"] += wd.sum(0).cpu()
                        routing_acc["sum_w_sq"] += (wd * wd).sum(0).cpu()
                        pc = wd.clamp_min(1e-12)
                        routing_acc["entropy"] += float(
                            -(pc.log() * wd).sum(-1).sum().item())
                        denom_pos = (wd * wd).sum(-1).clamp_min(1e-12)
                        routing_acc["eff_pos"] += float(
                            (1.0 / denom_pos).sum().item())
                        routing_acc["n"] += int(wf.shape[0])

                    st = last.get("state")
                    if st is not None:
                        sf = st.reshape(-1, n_dots, st.shape[-1])[:take]
                        sf = sf.float()
                        state_dim = int(sf.shape[-1])
                        norms = sf.norm(dim=-1)
                        state_norm_sum += float(norms.mean().item()
                                                * sf.shape[0])
                        state_count += int(sf.shape[0])
                        normed = sf / norms.unsqueeze(-1).clamp_min(1e-12)
                        # einsum already sums over the position axis; summing
                        # dim 0 again would collapse the [N, N] matrix to one
                        # row and broadcast it (the first run reported four
                        # identical, non-symmetric rows).
                        gram = torch.einsum("pnd,pme->nm", normed, normed)
                        state_gram += gram.double().cpu()
                        # deterministic evenly-spaced state rows for spectra
                        for gi in range(take):
                            gidx = pos_seen + gi
                            if gidx in sample_targets:
                                sample_states.append(sf[gi].detach().cpu())

                if rows is not None and not read_geometry_issues:
                    for pi in range(n_passes):
                        acc = read_acc.get(pi)
                        if acc is None:
                            acc = {
                                "entropy": torch.zeros(n_dots),
                                "dist_back": torch.zeros(n_dots),
                                "argmax_dist": torch.zeros(n_dots),
                                "frac_d0": torch.zeros(n_dots),
                                "js": torch.zeros(n_dots, n_dots),
                                "count": 0,
                                "distance_bins": 0,
                                "meta": None,
                            }
                            read_acc[pi] = acc
                        _dot_read_metrics(
                            region=last_region, rows=rows,
                            pass_idx=pi, take=take,
                            accumulators=read_acc)
                pos_seen += int(take)
    finally:
        hook.remove()

    # ---- routing / state summaries --------------------------------------
    routing = None
    if routing_acc["n"] > 0:
        npos = int(routing_acc["n"])
        routing = routing_summary_from_moments(
            npos,
            routing_acc["sum_w"].tolist(),
            routing_acc["sum_w_sq"].tolist(),
            routing_acc["entropy"],
            routing_acc["eff_pos"])
    routing_entropy = routing["entropy"] if routing else None

    state_pair = (state_gram / max(state_count, 1)).tolist()
    offdiag = [state_pair[a][b] for a in range(n_dots)
               for b in range(a + 1, n_dots)]
    sample_tensor = (torch.stack(sample_states, dim=0)
                     if sample_states
                     else torch.zeros(0, n_dots, state_dim or 1))
    state = {
        "pairwise_cosine": state_pair,
        "pairwise_cosine_mean_offdiag": (
            sum(offdiag) / len(offdiag) if offdiag else 0.0),
        "mean_state_norm": (state_norm_sum / max(state_count, 1)),
        "n_positions": int(state_count),
        "n_sample_rows": int(sample_tensor.shape[0]),
        "spectrum_overall": _spectrum_from_torch(
            torch, sample_tensor.reshape(sample_tensor.shape[0], -1)),
        "spectrum_per_dot": [
            _spectrum_from_torch(torch, sample_tensor[:, k, :])
            for k in range(n_dots)
        ],
    }

    # ---- read summary ----------------------------------------------------
    by_pass = []
    for pi in sorted(read_acc):
        acc = read_acc[pi]
        cnt = max(int(acc["count"]), 1)
        D = int(acc["distance_bins"])
        ent = (acc["entropy"] / cnt).tolist()
        max_ent = math.log(D) if D > 1 else 0.0
        meta = acc["meta"] or {}
        by_pass.append({
            "pass": pi + 1,
            "distance_bins": D,
            "dot_read_entropy": ent,
            "dot_read_entropy_normalized": [
                (e / max_ent) if max_ent > 0 else 0.0 for e in ent],
            "dot_dist_back": (acc["dist_back"] / cnt).tolist(),
            "dot_argmax_dist_back": (acc["argmax_dist"] / cnt).tolist(),
            "dot_frac_distance0": (acc["frac_d0"] / cnt).tolist(),
            "pairwise_js": (acc["js"] / cnt).tolist(),
            "global_mix": meta.get("global_mix"),
            "global_read_kind": meta.get("global_read_kind"),
            "global_read_included": bool(meta.get("global_read_included")),
            "global_read_issue": meta.get("global_read_issue"),
        })
    read_issues = list(read_geometry_issues)
    for entry in by_pass:
        issue = entry.get("global_read_issue")
        if issue and issue not in read_issues:
            read_issues.append(issue)
    read_summary = {
        "region_index": len(model.regions) - 1,
        "window_mode": getattr(last_region, "window_mode", "contiguous"),
        "global_read": bool(getattr(last_region, "global_read", False)),
        "supported": not read_issues,
        "geometry_issues": list(read_geometry_issues),
        "issues": read_issues,
        "by_pass": by_pass,
    }
    if by_pass:
        read_summary.update(by_pass[-1])
    else:
        read_summary.update({
            "pass": None, "distance_bins": 0,
            "dot_read_entropy": [], "dot_read_entropy_normalized": [],
            "dot_dist_back": [], "dot_argmax_dist_back": [],
            "dot_frac_distance0": [], "pairwise_js": [],
            "global_mix": None, "global_read_kind": None,
            "global_read_included": False, "global_read_issue": None,
        })

    bpc = {
        "final": final_nll_sum / denom,
        "per_pass": [
            (v / denom) if present else None
            for v, present in zip(pass_nll_sums or [],
                                  pass_nll_present or [])
        ],
        "per_dot_log_pi": ([v / denom for v in dot_nll_sums]
                           if dot_nll_sums is not None else None),
        "weight_entropy": routing_entropy,
    }

    # ---- drop-one / alone / oracle / controls ----------------------------
    ablation = None
    if do_ablation:
        base_nll = (torch.cat(base_nll_chunks) if base_nll_chunks
                    else torch.zeros(0))
        base_bpc = _bpc_from_pos_nll(base_nll, n_chars)
        drop_bpc = {}
        drop_delta = {}
        alone_bpc = {}
        alone_nlls = []
        for k in range(n_dots):
            dnll = _single_variant_nll(
                model, batches, dev, tau0, ablate_dot=k)
            dbpc = _bpc_from_pos_nll(dnll, n_chars)
            drop_bpc[str(k)] = dbpc
            drop_delta[str(k)] = dbpc - base_bpc
            anll = _single_variant_nll(
                model, batches, dev, tau0, pool_only_dot=k)
            alone_nlls.append(anll)
            alone_bpc[str(k)] = _bpc_from_pos_nll(anll, n_chars)
        stack = torch.stack(alone_nlls, dim=-1)              # [P, N]
        oracle = _bpc_from_pos_nll(stack.min(dim=-1).values, n_chars)
        ablation = {
            "base_bpc": base_bpc,
            "drop_one_bpc": drop_bpc,
            "drop_one_delta_bpc": drop_delta,
            "alone_bpc": alone_bpc,
            "best_single_dot_bpc": min(alone_bpc.values()),
            "oracle_bpc": oracle,
            "headroom_bpc": base_bpc - oracle,
        }
        if do_controls:
            controls = {}
            for mode in ("uniform", "shuffle_t", "shuffle_n"):
                with _weight_control(model, mode, seed=control_seed):
                    cnll = _single_variant_nll(model, batches, dev, tau0)
                cbpc = _bpc_from_pos_nll(cnll, n_chars)
                controls[mode] = {"bpc": cbpc, "delta": cbpc - base_bpc}
            ablation["controls"] = controls

    vocab_path = vocab or config.get("ubm", {}).get(
        "vocab_file", "UBM/vocab_v0.json")
    report = {
        "checkpoint": str(checkpoint_path),
        "ckpt_dir": r["ckpt_dir"],
        "best_step": best_step,
        "config_name": config.get("name"),
        "vocab_file": str(vocab_path),
        "vocab_sha256": fingerprint(vocab_path),
        "text": {
            "file": text_file,
            "inline_text": text is not None,
            "n_tokens": len(ids),
            "n_positions": int(n_counted),
            "n_chars": int(n_chars),
            "max_chars": max_chars,
            "seq_len": context,
        },
        "bpc": bpc,
        "routing": routing,
        "state": state,
        "read": read_summary,
        "ablation": ablation,
    }
    report = _round_nested(report)

    if save_name and out_dir is not None:
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        (out / f"{save_name}.json").write_text(
            json.dumps(report, indent=1))
    return report


def _parse_max_chars(s: str):
    if s in ("", "0", "none", "None", "null", "full"):
        return None
    return int(s)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ckpt", required=True,
                    help="checkpoint .pt or directory containing checkpoint.pt")
    ap.add_argument("--config", default=None)
    ap.add_argument("--vocab", default=None)
    ap.add_argument("--text-file", default=None)
    ap.add_argument("--max-chars", default="0",
                    help="0/none/full = use the full text")
    ap.add_argument("--out", default=None,
                    help="output JSON file or directory for clean_diagnostics.json")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--spectrum-rows", type=int, default=512)
    ap.add_argument("--skip-ablation", action="store_true")
    ap.add_argument("--skip-controls", action="store_true")
    args = ap.parse_args(argv)
    out_dir = save_name = None
    if args.out:
        p = Path(args.out)
        if p.suffix.lower() == ".json":
            out_dir, save_name = p.parent, p.stem
        else:
            out_dir, save_name = p, "clean_diagnostics"
    report = run(
        args.ckpt, args.config, out_dir, vocab=args.vocab,
        text_file=args.text_file,
        max_chars=_parse_max_chars(args.max_chars),
        device=args.device, spectrum_rows=args.spectrum_rows,
        do_ablation=not args.skip_ablation,
        do_controls=not args.skip_controls,
        save_name=save_name)
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
