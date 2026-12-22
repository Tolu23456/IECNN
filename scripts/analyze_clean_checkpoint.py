"""Deep diagnostic analysis of a trained clean-lane checkpoint (inference only).

This script does not train or modify the checkpoint.  It answers "how is the
trained model actually behaving?" by measuring, on the ordered validation
stream:

* parameter geometry per dot (norms, pairwise cosine, matrix effective rank);
* corrected per-pass dot-state geometry (cosine, norm, cross-pass drift) and
  per-position state change;
* carried-state gates (LUG update gate z) and a reset-carry ablation measuring
  how much the cross-position recurrence actually contributes;
* window-read geometry: per-dot mass over every lag bin, entropy, expected
  lag, and pairwise JS between read distributions;
* final-pass dot-output diversity (pairwise JS, argmax agreement, entropy);
* routing decomposition into its JS / gamma / gate terms and post-hoc router
  variants on the trained final logits (drop a term, trust accumulation,
  pooling temperature, subsets, mixture, oracle);
* a broad set of final-logit pooling variants (subset, uniform, top-2,
  oracle, temperature) to bound how much consensus/headroom is left.

All heavy work streams over batches, so no [positions, dots, vocab] tensor is
kept in memory.
"""
from __future__ import annotations

import argparse
import contextlib
import json
import math
import types
from collections import defaultdict
from pathlib import Path

import torch
import torch.nn.functional as F

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from diagnostics.clean_lane import (
    _build_batches,
    _pairwise_js_batch,
    _read_window_scores,
)
from diagnostics.clean_metrics import routing_summary_from_moments
from diagnostics.common import load_run
from models import consensus
from train.evaluate import prepare_text


def _bpc(nll: float, n_chars: int) -> float:
    return float(nll) / (math.log(2) * max(int(n_chars), 1))


def _round_number(x, ndigits=6):
    if isinstance(x, bool) or x is None:
        return x
    if isinstance(x, int):
        return x
    if isinstance(x, float):
        return round(x, ndigits) if math.isfinite(x) else None
    return x


def _round_nested(obj, ndigits=6):
    if isinstance(obj, dict):
        return {k: _round_nested(v, ndigits) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_round_nested(v, ndigits) for v in obj]
    if torch.is_tensor(obj):
        return _round_nested(obj.detach().cpu().tolist(), ndigits)
    return _round_number(obj, ndigits)


def _safe_cos_matrix(rows: torch.Tensor) -> list[list[float]]:
    """Cosine matrix for [N, D] rows (diagonal is 1 for nonzero rows)."""
    v = rows.float()
    v = v / v.norm(dim=1, keepdim=True).clamp_min(1e-12)
    return (v @ v.t()).cpu().tolist()


def _param_summary(model, reg) -> dict:
    dots = reg.dots
    n = dots.N
    out = {
        "total_parameters": int(sum(p.numel() for p in model.parameters())),
        "region": {
            "n_dots": int(reg.n_dots),
            "n_passes": int(reg.n_passes),
            "n_regions": int(len(model.regions)),
            "span": int(getattr(dots, "span", reg.span)),
            "share_pass_params": bool(getattr(dots, "shared", False)),
            "cell": str(getattr(dots, "cell", "?")),
            "state_carry": bool(getattr(dots, "carry_state", False)),
            "carry_chunk": int(getattr(dots, "carry_chunk", 0)),
            "in_ln": getattr(dots, "in_ln", None) is not None,
            "read_heads": int(getattr(dots, "read_heads", 1)),
            "alpha": float(reg.alpha.detach().cpu()),
            "beta": float(reg.beta.detach().cpu()),
            "rho": float(reg.rho),
            "kappa": float(reg.kappa),
            "head_mode": str(getattr(reg, "head_mode", "")),
            "pooling": str(getattr(reg, "pooling", "")),
            "use_weights": bool(getattr(reg, "use_weights", True)),
            "balanced_consensus": bool(getattr(reg, "balanced_consensus", False)),
            "cache_attention": bool(getattr(reg, "cache_attention", False)),
        },
        "dot_tensors": {},
    }

    for name, p in reg.named_parameters():
        if name.startswith("dots."):
            if p.ndim >= 2 and p.shape[0] == 1 and p.shape[1] == n:
                per = p[0].detach()
            elif p.ndim >= 2 and p.shape[0] == n:
                per = p.detach()
            else:
                continue
        else:
            if p.ndim >= 2 and p.shape[0] == n:
                per = p.detach()
            else:
                continue
        per = per.float().reshape(n, -1)
        norms = per.norm(dim=1).cpu().tolist()
        rec = {
            "shape": list(p.shape),
            "norms": norms,
            "pairwise_cosine": _safe_cos_matrix(per),
        }
        out["dot_tensors"][name] = rec

    # Effective matrix rank (participation ratio of squared singular values)
    # for the main per-dot matrices where a dot slice is a true 2-D matrix.
    rank_rec = {}
    for name, p in dots.named_parameters():
        per = None
        if p.ndim == 3 and p.shape[0] == n:
            per = p.detach().float()
        elif p.ndim == 4 and p.shape[0] == 1 and p.shape[1] == n:
            per = p[0].detach().float()
        if per is None or per.ndim != 3:
            continue
        try:
            s = torch.linalg.svdvals(per)
            s2 = s * s
            pr = (s2.sum(-1) ** 2) / s2.pow(2).sum(-1).clamp_min(1e-12)
            rank_rec[name] = {
                "matrix_shape": list(per.shape[1:]),
                "participation_ratio_per_dot": pr.cpu().tolist(),
            }
        except Exception as exc:  # pragma: no cover - diagnostic safety
            rank_rec[name] = {"error": str(exc)}
    out["matrix_effective_rank"] = rank_rec
    return out


@contextlib.contextmanager
def _capture_carry_gates(dots, holder: list):
    orig = dots._carry_scan

    def wrapped(self, a, bb, s_init):
        out = orig(a, bb, s_init)
        holder.append(a.detach())
        return out

    dots._carry_scan = types.MethodType(wrapped, dots)
    try:
        yield holder
    finally:
        try:
            delattr(dots, "_carry_scan")
        except AttributeError:
            dots._carry_scan = orig


@contextlib.contextmanager
def _reset_carry_each_position(dots):
    orig = dots._carry_scan

    def reset(self, a, bb, s_init):
        # a, bb: [B,T,N,d_s], s_init: [B,N,d_s] -> use s0 at every position
        return a * s_init[:, None, :, :] + bb

    dots._carry_scan = types.MethodType(reset, dots)
    try:
        yield
    finally:
        try:
            delattr(dots, "_carry_scan")
        except AttributeError:
            dots._carry_scan = orig


@contextlib.contextmanager
def _capture_region_rows(reg, holder: dict):
    def hook(_mod, args, kwargs):
        rows = args[0] if args else kwargs.get("rows")
        if rows is not None:
            holder["rows"] = rows.detach()

    handle = reg.register_forward_pre_hook(hook, with_kwargs=True)
    try:
        yield holder
    finally:
        handle.remove()


@torch.no_grad()
def _eval_nll(model, batches, tau0: float, device) -> float:
    total = 0.0
    for xs, ys, _L, take, _n_rows, _ntok in batches:
        x = torch.tensor(xs, dtype=torch.long, device=device)
        y = torch.tensor(ys, dtype=torch.long, device=device)
        out = model(x, tau0=tau0, floor=0.0)
        lp = out["final_log_probs"]
        nll = -lp.gather(2, y.unsqueeze(2)).squeeze(2).reshape(-1)[:take]
        total += float(nll.double().sum().item())
    return total


def _pool_nll_sum(lp: torch.Tensor, w: torch.Tensor, y: torch.Tensor) -> float:
    """Sum of per-position NLL for log-linear pooling of lp [n,N,V]."""
    lb = consensus.pool_log_linear(lp, w)
    nll = -lb.gather(1, y[:, None]).squeeze(1)
    return float(nll.double().sum().item())


@torch.no_grad()
def analyze(r: dict, text: str, *, max_chars: int | None = None,
            device: str = "cpu") -> dict:
    model, config, ubm = r["model"], r["config"], r["ubm"]
    tau0 = float(r["tau0"])
    dev = torch.device(device)
    model.to(dev).eval()

    ids, expand_len = prepare_text(ubm, text)
    context = int(config.get("data", {}).get("seq_len", 256) or 256)
    try:
        from train.evaluate import EVAL_BATCH
    except Exception:
        EVAL_BATCH = 4
    batches, n_counted, n_chars = _build_batches(
        ids, expand_len, context, int(EVAL_BATCH), max_chars)
    chars_per_pos = [int(v) for v in expand_len[1:1 + n_counted]]
    n_dots = int(model.regions[-1].n_dots)
    n_passes = int(model.regions[-1].n_passes)
    reg = model.regions[-1]
    dots = reg.dots
    ds = int(dots.d_s)

    alpha = float(reg.alpha.detach().cpu())
    beta = float(reg.beta.detach().cpu())
    rho = float(reg.rho)
    kappa = float(reg.kappa)
    g_w = dots._sel(0, dots.g_w).detach().float()   # [N, d_s]
    g_b = dots._sel(0, dots.g_b).detach().float()   # [N]

    # ---- accumulators -------------------------------------------------
    pass_stats = [{
        "n": 0,
        "sum_w": torch.zeros(n_dots, dtype=torch.float64),
        "sum_w_sq": torch.zeros(n_dots, dtype=torch.float64),
        "entropy": 0.0,
        "eff_pos": 0.0,
        "nll_dot": torch.zeros(n_dots, dtype=torch.float64),
        "top1_dot": torch.zeros(n_dots, dtype=torch.float64),
        "argmax": torch.zeros(n_dots, dtype=torch.float64),
        "nll_pool": 0.0,
        # corrected pairwise cosine of dot states
        "state_cos_sum": torch.zeros(n_dots, n_dots, dtype=torch.float64),
        "state_count": 0,
        "state_norm_sum": torch.zeros(n_dots, dtype=torch.float64),
        "state_rel_change_sum": torch.zeros(n_dots, dtype=torch.float64),
        "state_adj_cos_sum": torch.zeros(n_dots, dtype=torch.float64),
        "state_adj_count": 0,
        # carry gate z moments per dot
        "gate_sum": torch.zeros(n_dots, dtype=torch.float64),
        "gate_sq_sum": torch.zeros(n_dots, dtype=torch.float64),
        "gate_gt_half": torch.zeros(n_dots, dtype=torch.float64),
        "gate_gt_09": torch.zeros(n_dots, dtype=torch.float64),
        "gate_lt_01": torch.zeros(n_dots, dtype=torch.float64),
        "gate_count": 0,
        # routing component sums
        "comp_js_sum": torch.zeros(n_dots, dtype=torch.float64),
        "comp_gamma_sum": torch.zeros(n_dots, dtype=torch.float64),
        "comp_gate_sum": torch.zeros(n_dots, dtype=torch.float64),
        "comp_trust_sum": torch.zeros(n_dots, dtype=torch.float64),
        "comp_weight_sum": torch.zeros(n_dots, dtype=torch.float64),
        "comp_js_spread": 0.0,
        "comp_gamma_spread": 0.0,
        "comp_gate_spread": 0.0,
        "weight_recon_max_err": 0.0,
    } for _ in range(n_passes)]

    final = {
        "n": 0,
        "sum_w": torch.zeros(n_dots, dtype=torch.float64),
        "sum_w_sq": torch.zeros(n_dots, dtype=torch.float64),
        "entropy": 0.0,
        "eff_pos": 0.0,
        "nll_dot": torch.zeros(n_dots, dtype=torch.float64),
        "top1_dot": torch.zeros(n_dots, dtype=torch.float64),
        "argmax": torch.zeros(n_dots, dtype=torch.float64),
        "nll_pool": 0.0,
        "best_counts": torch.zeros(n_dots, dtype=torch.float64),
        "gate_best": 0,
        "weight_on_best": 0.0,
        "rescue": torch.zeros(n_dots, dtype=torch.float64),
        "best_but_pooled_wrong": torch.zeros(n_dots, dtype=torch.float64),
        "weight_correct": torch.zeros(n_dots, dtype=torch.float64),
        "weight_wrong": torch.zeros(n_dots, dtype=torch.float64),
        "n_correct_dot": torch.zeros(n_dots, dtype=torch.float64),
        "n_wrong_dot": torch.zeros(n_dots, dtype=torch.float64),
        "pooled_correct": 0,
        "gamma_sum": torch.zeros(n_dots, dtype=torch.float64),
        "gamma_sq_sum": torch.zeros(n_dots, dtype=torch.float64),
        "entropy_dot_sum": torch.zeros(n_dots, dtype=torch.float64),
        "maxprob_dot_sum": torch.zeros(n_dots, dtype=torch.float64),
        "output_pair_js": torch.zeros(n_dots, n_dots, dtype=torch.float64),
        "output_argmax_agree": torch.zeros(n_dots, n_dots, dtype=torch.float64),
        "output_pair_count": 0,
    }
    final_rows = {"w": [], "nll_dot": []}

    variant_nll = defaultdict(float)
    router_variant_nll = defaultdict(float)
    variant_counts = {"n": 0}

    read_acc = {
        "count": 0,
        "bins": None,
        "bin_mass": None,
        "entropy": torch.zeros(n_dots, dtype=torch.float64),
        "expected_lag": torch.zeros(n_dots, dtype=torch.float64),
        "top1_lag_mean": torch.zeros(n_dots, dtype=torch.float64),
        "top1_lag0": torch.zeros(n_dots, dtype=torch.float64),
        "top1_lag_le1": torch.zeros(n_dots, dtype=torch.float64),
        "mass_le1": torch.zeros(n_dots, dtype=torch.float64),
        "mass_gt16": torch.zeros(n_dots, dtype=torch.float64),
        "mass_gt32": torch.zeros(n_dots, dtype=torch.float64),
        "lag_mass": None,
        "js": torch.zeros(n_dots, n_dots, dtype=torch.float64),
        "span": int(dots.span),
    }

    n_pair = max(n_passes - 1, 0)
    cross_pass = {
        "state_cos": [torch.zeros(n_dots, dtype=torch.float64)
                      for _ in range(n_pair)],
        "state_rel_diff": [torch.zeros(n_dots, dtype=torch.float64)
                           for _ in range(n_pair)],
        "count": [0] * n_pair,
    }
    profile = {
        "cnt_pos": torch.zeros(context, dtype=torch.float64),
        "chars_pos_sum": torch.zeros(context, dtype=torch.float64),
        "nll_pos_sum": torch.zeros(context, dtype=torch.float64),
        "weight_pos_sum": torch.zeros(context, n_dots, dtype=torch.float64),
        "nll_dot_pos_sum": torch.zeros(context, n_dots, dtype=torch.float64),
    }
    char_profile = {}

    gates_buf = []
    rows_holder = {}
    pos_seen = 0
    with _capture_carry_gates(dots, gates_buf), \
            _capture_region_rows(reg, rows_holder):
        for b_idx, (xs, ys, L, take, _n_rows, _ntok) in enumerate(batches):
            x = torch.tensor(xs, dtype=torch.long, device=dev)
            y = torch.tensor(ys, dtype=torch.long, device=dev)
            B = int(x.shape[0])
            T = int(x.shape[1])
            gates_buf.clear()
            rows_holder.clear()
            out = model(x, tau0=tau0, floor=0.0)
            pp = out.get("per_pass_last_region") or []
            if len(pp) != n_passes:
                raise RuntimeError(
                    f"expected {n_passes} passes, got {len(pp)}")
            gates = list(gates_buf)
            if len(gates) != n_passes:
                raise RuntimeError(
                    f"expected {n_passes} carry scans, got {len(gates)}")
            rows = rows_holder.get("rows")

            yf = y.reshape(-1)[:take]
            batch_chars = chars_per_pos[pos_seen:pos_seen + take]
            pos_seen += int(take)

            states_for_cross = []
            v_dim = int(pp[-1]["log_pi"].shape[-1])
            final_lp = pp[-1]["log_pi"].reshape(-1, n_dots, v_dim)[:take]
            final_w = pp[-1]["weights"].reshape(-1, n_dots)[:take].detach().float()

            for p, entry in enumerate(pp):
                st = pass_stats[p]
                lp = entry["log_pi"].reshape(-1, n_dots, v_dim)[:take]
                w = entry["weights"].reshape(-1, n_dots)[:take].float()
                log_b = entry["log_b"].reshape(-1, -1)[:take]
                state = entry["state"].reshape(-1, n_dots, ds)[:take].float()
                gamma = entry["gamma"].reshape(-1, n_dots)[:take].float()

                dn = -lp.gather(
                    -1, yf[:, None, None].expand(take, n_dots, 1)).squeeze(-1)
                nll_pool = -log_b.gather(1, yf[:, None]).squeeze(1)
                wd = w.double()
                n = int(take)
                st["n"] += n
                st["sum_w"] += wd.sum(0).cpu()
                st["sum_w_sq"] += (wd * wd).sum(0).cpu()
                st["entropy"] += float(
                    -(wd.clamp_min(1e-12).log() * wd).sum().item())
                st["eff_pos"] += float(
                    (1.0 / (wd * wd).sum(-1).clamp_min(1e-12)).sum().item())
                st["nll_dot"] += dn.detach().double().sum(0).cpu()
                st["top1_dot"] += (lp.argmax(-1) == yf[:, None]).sum(0).double().cpu()
                gate_arg = w.argmax(-1)
                st["argmax"] += torch.bincount(
                    gate_arg.cpu(), minlength=n_dots).double()
                st["nll_pool"] += float(nll_pool.double().sum().item())

                # ---- corrected state geometry ---------------------------
                norms = state.norm(dim=-1)
                st["state_norm_sum"] += norms.sum(0).double().cpu()
                st["state_count"] += n
                normed = state / norms.unsqueeze(-1).clamp_min(1e-12)
                # p positions, n dots, d state dim -> dot x dot cosine sum
                st["state_cos_sum"] += torch.einsum(
                    "pnd,pmd->nm", normed.double(), normed.double()).cpu()

                # adjacent-position state cosine / relative change
                if T > 1:
                    st4 = entry["state"].reshape(B, T, n_dots, ds)[:, :, :, :].float()
                    a = st4[:, :-1].reshape(-1, n_dots, ds)
                    b = st4[:, 1:].reshape(-1, n_dots, ds)
                    # row i of a corresponds to next-position flat index
                    flat_idx = (
                        torch.arange(B, device=dev)[:, None] * T
                        + torch.arange(1, T, device=dev)[None, :]
                    ).reshape(-1)
                    m = flat_idx < take
                    if bool(m.any()):
                        aa = a[m]
                        bb = b[m]
                        na = aa.norm(dim=-1).clamp_min(1e-12)
                        nb = bb.norm(dim=-1).clamp_min(1e-12)
                        cos = (aa * bb).sum(-1) / (na * nb)
                        rel = (bb - aa).norm(dim=-1) / nb
                        st["state_adj_cos_sum"] += cos.sum(0).double().cpu()
                        st["state_rel_change_sum"] += rel.sum(0).double().cpu()
                        st["state_adj_count"] += int(aa.shape[0])

                # ---- carry gate z moments -------------------------------
                z = gates[p].reshape(-1, n_dots, ds)[:take].float()
                z_d = z.double()
                st["gate_sum"] += z_d.sum(dim=(0, 2)).cpu()
                st["gate_sq_sum"] += (z_d * z_d).sum(dim=(0, 2)).cpu()
                st["gate_gt_half"] += (z > 0.5).sum(dim=(0, 2)).double().cpu()
                st["gate_gt_09"] += (z > 0.9).sum(dim=(0, 2)).double().cpu()
                st["gate_lt_01"] += (z < 0.1).sum(dim=(0, 2)).double().cpu()
                st["gate_count"] += n * ds

                # ---- routing component decomposition --------------------
                # Reconstruct u = alpha*(-JS) + beta*gamma + gate;
                # trust_p = rho*trust_{p-1} + u; w = softmax(trust/tau_p).
                pi = lp.exp()
                total = pi.sum(dim=1, keepdim=True)
                loo = (total - pi) / max(n_dots - 1, 1)
                js = consensus.js_from_parts_fast(pi, lp, loo)
                trust_term = torch.einsum(
                    "pnd,nd->pn", state, g_w.to(dev)) + g_b.to(dev)
                comp_js = -alpha * js
                comp_gamma = beta * gamma
                comp_gate = trust_term
                comps = {
                    "js": comp_js,
                    "gamma": comp_gamma,
                    "gate": comp_gate,
                }
                # Sequential trust recursion for this batch.
                if p == 0:
                    batch_trust = {
                        "full": comp_js + comp_gamma + comp_gate,
                        "no_js": comp_gamma + comp_gate,
                        "no_gamma": comp_js + comp_gate,
                        "no_gate": comp_js + comp_gamma,
                        "only_gamma": comp_gamma,
                        "only_js": comp_js,
                        "only_gate": comp_gate,
                        "last_only": comp_js + comp_gamma + comp_gate,
                    }
                else:
                    prev = batch_trust
                    batch_trust = {
                        "full": rho * prev["full"] + comp_js + comp_gamma + comp_gate,
                        "no_js": rho * prev["no_js"] + comp_gamma + comp_gate,
                        "no_gamma": rho * prev["no_gamma"] + comp_js + comp_gate,
                        "no_gate": rho * prev["no_gate"] + comp_js + comp_gamma,
                        "only_gamma": rho * prev["only_gamma"] + comp_gamma,
                        "only_js": rho * prev["only_js"] + comp_js,
                        "only_gate": rho * prev["only_gate"] + comp_gate,
                        "last_only": comp_js + comp_gamma + comp_gate,
                    }
                # components mean per dot and spread across dots
                st["comp_js_sum"] += comp_js.detach().double().sum(0).cpu()
                st["comp_gamma_sum"] += comp_gamma.detach().double().sum(0).cpu()
                st["comp_gate_sum"] += comp_gate.detach().double().sum(0).cpu()
                st["comp_trust_sum"] += batch_trust["full"].detach().double().sum(0).cpu()
                st["comp_weight_sum"] += w.detach().double().sum(0).cpu()
                for key, acc_key in (("js", "comp_js_spread"),
                                     ("gamma", "comp_gamma_spread"),
                                     ("gate", "comp_gate_spread")):
                    c = comps[key]
                    spread = (c - c.mean(-1, keepdim=True)).pow(2).mean(-1).sqrt()
                    st[acc_key] += float(spread.mean().item())
                tau_p = tau0 * (kappa ** p)
                w_rec = F.softmax(
                    batch_trust["full"].clamp(-20.0, 20.0) / max(tau_p, 1e-9),
                    dim=-1)
                st["weight_recon_max_err"] = max(
                    st["weight_recon_max_err"],
                    float((w_rec.detach().float() - w).abs().max().item()))

                if p == n_passes - 1:
                    # router variants on the same final logits
                    for key in ("full", "no_js", "no_gamma", "no_gate",
                                "only_gamma", "only_js", "only_gate",
                                "last_only"):
                        tr = batch_trust[key]
                        wv = F.softmax(
                            tr.clamp(-20.0, 20.0) / max(tau_p, 1e-9), dim=-1)
                        router_variant_nll[key] += _pool_nll_sum(
                            final_lp, wv.detach().float(), yf)

                states_for_cross.append(
                    entry["state"].reshape(-1, n_dots, ds)[:take].float())

                # ---- final-pass extras ----------------------------------
                if p == n_passes - 1:
                    best = dn.argmin(-1)
                    st["nll_pool"] = st["nll_pool"]
                    final["n"] += n
                    final["sum_w"] += wd.sum(0).cpu()
                    final["sum_w_sq"] += (wd * wd).sum(0).cpu()
                    final["entropy"] += float(
                        -(wd.clamp_min(1e-12).log() * wd).sum().item())
                    final["eff_pos"] += float(
                        (1.0 / (wd * wd).sum(-1).clamp_min(1e-12)).sum().item())
                    final["nll_dot"] += dn.detach().double().sum(0).cpu()
                    dot_correct = lp.argmax(-1) == yf[:, None]
                    pooled_correct = log_b.argmax(-1) == yf
                    final["top1_dot"] += dot_correct.double().sum(0).cpu()
                    final["argmax"] += torch.bincount(
                        gate_arg.cpu(), minlength=n_dots).double()
                    final["nll_pool"] += float(nll_pool.double().sum().item())
                    final["best_counts"] += torch.bincount(
                        best.cpu(), minlength=n_dots).double()
                    final["gate_best"] += int((gate_arg == best).sum().item())
                    final["weight_on_best"] += float(
                        w.gather(1, best[:, None]).sum().item())
                    final["rescue"] += (
                        dot_correct & ~pooled_correct[:, None]
                    ).double().sum(0).cpu()
                    final["best_but_pooled_wrong"] += (
                        (best[:, None] == torch.arange(n_dots, device=dev))
                        & ~pooled_correct[:, None]
                    ).double().sum(0).cpu()
                    final["weight_correct"] += (
                        wd * dot_correct.double()).sum(0).cpu()
                    final["weight_wrong"] += (
                        wd * (~dot_correct).double()).sum(0).cpu()
                    final["n_correct_dot"] += dot_correct.double().sum(0).cpu()
                    final["n_wrong_dot"] += (~dot_correct).double().sum(0).cpu()
                    final["pooled_correct"] += int(pooled_correct.sum().item())
                    final["gamma_sum"] += gamma.detach().double().sum(0).cpu()
                    final["gamma_sq_sum"] += (gamma.detach().double() ** 2).sum(0).cpu()
                    final["entropy_dot_sum"] += (
                        (-(pi * lp)).sum(-1).detach().double().sum(0).cpu())
                    final["maxprob_dot_sum"] += (
                        pi.max(-1).values.detach().double().sum(0).cpu())

                    # output distribution diversity
                    for a in range(n_dots):
                        for bb in range(a + 1, n_dots):
                            pa = pi[:, a]
                            pb = pi[:, bb]
                            m = 0.5 * (pa + pb)
                            logm = m.clamp_min(1e-9).log()
                            jsv = (
                                0.5 * (pa * (lp[:, a] - logm)).sum(-1)
                                + 0.5 * (pb * (lp[:, bb] - logm)).sum(-1)
                            )
                            final["output_pair_js"][a, bb] += (
                                jsv.detach().double().sum().cpu())
                            agree = (lp[:, a].argmax(-1)
                                     == lp[:, bb].argmax(-1))
                            final["output_argmax_agree"][a, bb] += (
                                agree.double().sum().cpu())
                    final["output_pair_count"] += n

                    final_rows["w"].append(w.detach().cpu())
                    final_rows["nll_dot"].append(dn.detach().float().cpu())

                    # ---- position-within-window and expansion profiles ---
                    pos_cpu = (torch.arange(take, device=dev) % T).cpu()
                    pool_nll_cpu = nll_pool.detach().double().cpu()
                    w_cpu = wd.detach().cpu()
                    dn_cpu = dn.detach().double().cpu()
                    chars_cpu = torch.tensor(batch_chars, dtype=torch.float64)
                    profile["cnt_pos"] += torch.bincount(
                        pos_cpu, minlength=context).double()
                    profile["chars_pos_sum"] += torch.bincount(
                        pos_cpu, weights=chars_cpu,
                        minlength=context).double()
                    profile["nll_pos_sum"] += torch.bincount(
                        pos_cpu, weights=pool_nll_cpu,
                        minlength=context).double()
                    for kk in range(n_dots):
                        profile["weight_pos_sum"][:, kk] += torch.bincount(
                            pos_cpu, weights=w_cpu[:, kk],
                            minlength=context).double()
                        profile["nll_dot_pos_sum"][:, kk] += torch.bincount(
                            pos_cpu, weights=dn_cpu[:, kk],
                            minlength=context).double()
                    ct = torch.tensor(batch_chars, dtype=torch.long)
                    for val in ct.unique().tolist():
                        m = ct == int(val)
                        rec = char_profile.setdefault(
                            int(val), {"n": 0, "nll": 0.0})
                        rec["n"] += int(m.sum().item())
                        rec["nll"] += float(pool_nll_cpu[m].sum().item())

                    # ---- final pooling variants -------------------------
                    variant_counts["n"] += n
                    variant_nll["trained_pool"] += float(
                        _pool_nll_sum(final_lp, w, yf))
                    uniform = torch.full_like(w, 1.0 / n_dots)
                    variant_nll["uniform"] += _pool_nll_sum(
                        final_lp, uniform, yf)
                    onehot = torch.zeros_like(w)
                    onehot.scatter_(1, gate_arg[:, None], 1.0)
                    variant_nll["gate_argmax"] += _pool_nll_sum(
                        final_lp, onehot, yf)
                    top2 = torch.zeros_like(w)
                    top2.scatter_(1, w.topk(2, dim=-1).indices, 1.0)
                    top2 = top2 / top2.sum(-1, keepdim=True)
                    variant_nll["top2"] += _pool_nll_sum(
                        final_lp, top2, yf)
                    variant_nll["oracle_dot"] += float(
                        dn.min(-1).values.double().sum().item())
                    # mixture pooling on the same final probabilities
                    mix = (w.unsqueeze(-1) * pi).sum(1).clamp_min(1e-12)
                    mix_nll = -(mix.log().gather(1, yf[:, None]).squeeze(1))
                    variant_nll["mixture"] += float(
                        mix_nll.double().sum().item())
                    # subset variants (the named gels are for the 4-dot
                    # baseline; other dot counts still get drop-one masks)
                    masks = {}
                    if n_dots == 4:
                        masks = {
                            "only_03": [1, 0, 0, 1],
                            "drop_1": [1, 0, 1, 1],
                            "drop_2": [1, 1, 0, 1],
                        }
                    for name, mvals in masks.items():
                        mask = torch.tensor(
                            mvals, dtype=w.dtype, device=dev).unsqueeze(0)
                        ww = w * mask
                        ww = ww / ww.sum(-1, keepdim=True).clamp_min(1e-12)
                        variant_nll[name + "_renorm"] += _pool_nll_sum(
                            final_lp, ww, yf)
                        # uniform over subset
                        u = mask.expand_as(w)
                        u = u / u.sum(-1, keepdim=True).clamp_min(1e-12)
                        variant_nll[name + "_uniform"] += _pool_nll_sum(
                            final_lp, u, yf)
                    # weight temperature sweep (label-free transform of w)
                    for temp in (0.5, 0.75, 1.5, 2.0):
                        wt = F.softmax(
                            w.clamp_min(1e-12).log() / temp, dim=-1)
                        variant_nll[f"weight_temp_{temp}"] += _pool_nll_sum(
                            final_lp, wt, yf)
                    # fixed single dots (also captured by bpc_dot below)
                    for k in range(n_dots):
                        wk = torch.zeros_like(w)
                        wk[:, k] = 1.0
                        variant_nll[f"dot_{k}_only"] += _pool_nll_sum(
                            final_lp, wk, yf)

            # cross-pass state drift
            if n_passes > 1:
                c_cnt = int(take)
                for p in range(n_passes - 1):
                    a = states_for_cross[p]
                    b = states_for_cross[p + 1]
                    na = a.norm(dim=-1).clamp_min(1e-12)
                    nb = b.norm(dim=-1).clamp_min(1e-12)
                    cos = (a * b).sum(-1) / (na * nb)
                    rel = (b - a).norm(dim=-1) / nb
                    cross_pass["state_cos"][p] += cos.double().sum(0).cpu()
                    cross_pass["state_rel_diff"][p] += rel.double().sum(0).cpu()
                    cross_pass["count"][p] += c_cnt

            # ---- read geometry ------------------------------------------
            if rows is not None:
                probs, offs, _meta = _read_window_scores(reg, rows, 0)
                # probs [B,T,N,w]
                pr = probs.reshape(B * T, n_dots, -1)[:take].float()
                if read_acc["bin_mass"] is None:
                    w_span = int(pr.shape[-1])
                    lags = (-offs).clamp_min(0).long().to(dev)  # slot lag
                    read_acc["_lags"] = lags
                    read_acc["_slot_for_lag"] = torch.argsort(lags).cpu()
                    bins = []
                    ranges = [(0, 0), (1, 1), (2, 2), (3, 3), (4, 7),
                              (8, 15), (16, 31), (32, 63)]
                    for lo, hi in ranges:
                        if lo >= w_span:
                            continue
                        hi = min(hi, w_span - 1)
                        bins.append((lo, hi))
                    read_acc["bins"] = [f"{lo}-{hi}" if lo != hi else f"{lo}"
                                        for lo, hi in bins]
                    read_acc["_bin_ranges"] = bins
                    read_acc["bin_mass"] = torch.zeros(
                        n_dots, len(bins), dtype=torch.float64)
                    read_acc["lag_mass"] = torch.zeros(
                        n_dots, w_span, dtype=torch.float64)
                lags = read_acc["_lags"]
                n_r = int(pr.shape[0])
                read_acc["count"] += n_r
                pc = pr.clamp_min(1e-12)
                read_acc["entropy"] += (
                    -(pc.log() * pr).sum(-1).double().sum(0).cpu())
                lagf = lags.float()[None, None, :]
                read_acc["expected_lag"] += (
                    (pr * lagf).sum(-1).double().sum(0).cpu())
                top_idx = pr.argmax(-1)
                top_lag = lags[top_idx]
                read_acc["top1_lag_mean"] += top_lag.double().sum(0).cpu()
                read_acc["top1_lag0"] += (top_lag == 0).double().sum(0).cpu()
                read_acc["top1_lag_le1"] += (top_lag <= 1).double().sum(0).cpu()
                read_acc["mass_le1"] += (
                    pr[..., lags <= 1].sum(-1).double().sum(0).cpu())
                read_acc["mass_gt16"] += (
                    pr[..., lags > 16].sum(-1).double().sum(0).cpu())
                read_acc["mass_gt32"] += (
                    pr[..., lags > 32].sum(-1).double().sum(0).cpu())
                # full lag histogram indexed by lag value (0..span-1)
                slot = read_acc["_slot_for_lag"].to(pr.device)
                read_acc["lag_mass"] += (
                    pr.sum(0).double()[:, slot].cpu())
                bm = []
                for lo, hi in read_acc["_bin_ranges"]:
                    m = (lags >= lo) & (lags <= hi)
                    bm.append(pr[..., m].sum(-1).double().sum(0))
                if bm:
                    read_acc["bin_mass"] += torch.stack(bm, dim=1).cpu()
                read_acc["js"] += _pairwise_js_batch(pr).double().cpu()

            pos_seen_after = pos_seen
            # ensure all rows counted exactly once
            if take <= 0:
                raise RuntimeError("zero take in batch")

    # ---- assemble per-pass summaries ----------------------------------
    passes_out = []
    for p, st in enumerate(pass_stats):
        n = max(int(st["n"]), 1)
        summary = routing_summary_from_moments(
            n, st["sum_w"].tolist(), st["sum_w_sq"].tolist(),
            st["entropy"], st["eff_pos"])
        sc = int(st["state_count"])
        cos = (st["state_cos_sum"] / max(sc, 1)).tolist()
        # force clean diag for report clarity
        for i in range(n_dots):
            if isinstance(cos, list) and len(cos) > i:
                cos[i][i] = 1.0 if sc > 0 else 0.0
        adjc = int(st["state_adj_count"])
        summary.update({
            "pass": p + 1,
            "bpc_pool": _bpc(st["nll_pool"], n_chars),
            "bpc_dot": [_bpc(float(v), n_chars)
                        for v in st["nll_dot"].tolist()],
            "top1_dot": [float(v) / n for v in st["top1_dot"].tolist()],
            "argmax_rate": [float(v) / n for v in st["argmax"].tolist()],
            "state_pairwise_cosine": cos,
            "state_mean_norm": (st["state_norm_sum"] / max(sc, 1)).tolist(),
            "state_adjacent_cosine": (
                (st["state_adj_cos_sum"] / max(adjc, 1)).tolist()
                if adjc else []),
            "state_adjacent_relative_change": (
                (st["state_rel_change_sum"] / max(adjc, 1)).tolist()
                if adjc else []),
            "carry_gate": {
                "mean": (st["gate_sum"] / max(int(st["gate_count"]), 1)).tolist(),
                "std": [
                    math.sqrt(max(
                        float(st["gate_sq_sum"][k]
                              / max(int(st["gate_count"]), 1)
                              - (st["gate_sum"][k]
                                 / max(int(st["gate_count"]), 1)) ** 2),
                        0.0))
                    for k in range(n_dots)
                ],
                "frac_gt_0.5": (
                    st["gate_gt_half"] / max(int(st["gate_count"]), 1)).tolist(),
                "frac_gt_0.9": (
                    st["gate_gt_09"] / max(int(st["gate_count"]), 1)).tolist(),
                "frac_lt_0.1": (
                    st["gate_lt_01"] / max(int(st["gate_count"]), 1)).tolist(),
            },
            "routing_components": {
                "js_mean": (st["comp_js_sum"] / n).tolist(),
                "gamma_mean": (st["comp_gamma_sum"] / n).tolist(),
                "gate_mean": (st["comp_gate_sum"] / n).tolist(),
                "trust_mean": (st["comp_trust_sum"] / n).tolist(),
                "weight_mean": (st["comp_weight_sum"] / n).tolist(),
                "js_across_dot_spread_mean": st["comp_js_spread"] / n,
                "gamma_across_dot_spread_mean": st["comp_gamma_spread"] / n,
                "gate_across_dot_spread_mean": st["comp_gate_spread"] / n,
                "weight_reconstruction_max_abs_err": st["weight_recon_max_err"],
            },
        })
        passes_out.append(summary)

    # ---- final summary -------------------------------------------------
    n_f = max(int(final["n"]), 1)
    final_routing = routing_summary_from_moments(
        n_f, final["sum_w"].tolist(), final["sum_w_sq"].tolist(),
        final["entropy"], final["eff_pos"])
    w_cat = torch.cat(final_rows["w"], 0) if final_rows["w"] else torch.zeros(0, n_dots)
    dn_cat = torch.cat(final_rows["nll_dot"], 0) if final_rows["nll_dot"] else torch.zeros(0, n_dots)
    qs = (0.01, 0.1, 0.5, 0.9, 0.99, 1.0)
    if w_cat.numel():
        qv = torch.quantile(w_cat, torch.tensor(qs, dtype=w_cat.dtype), dim=0)
        weight_quantiles = {
            f"p{int(round(q * 100)):02d}": [float(v) for v in qv[i].tolist()]
            for i, q in enumerate(qs)
        }
    else:
        weight_quantiles = {}
    try:
        nll_corr = torch.corrcoef(dn_cat.t()).tolist() if dn_cat.shape[0] > 1 else []
    except Exception:
        nll_corr = []
    final_routing.update({
        "n_positions": n_f,
        "n_chars": int(n_chars),
        "bpc_pool": _bpc(final["nll_pool"], n_chars),
        "bpc_dot": [_bpc(float(v), n_chars) for v in final["nll_dot"].tolist()],
        "top1_dot": [float(v) / n_f for v in final["top1_dot"].tolist()],
        "pooled_top1": float(final["pooled_correct"]) / n_f,
        "best_dot_share": [float(v) / n_f for v in final["best_counts"].tolist()],
        "gate_argmax_equals_best": final["gate_best"] / n_f,
        "weight_on_best_dot": final["weight_on_best"] / n_f,
        "mean_weight_when_dot_correct": [
            float(final["weight_correct"][k]
                  / max(float(final["n_correct_dot"][k]), 1.0))
            for k in range(n_dots)],
        "mean_weight_when_dot_wrong": [
            float(final["weight_wrong"][k]
                  / max(float(final["n_wrong_dot"][k]), 1.0))
            for k in range(n_dots)],
        "rescue_positions": [int(v) for v in final["rescue"].tolist()],
        "rescue_rate": [float(v) / n_f for v in final["rescue"].tolist()],
        "best_but_pooled_wrong": [int(v)
                                  for v in final["best_but_pooled_wrong"].tolist()],
        "weight_quantiles": weight_quantiles,
        "fraction_weight_gt_0.5": [
            float((w_cat[:, k] > 0.5).double().mean()) for k in range(n_dots)],
        "fraction_weight_gt_0.1": [
            float((w_cat[:, k] > 0.1).double().mean()) for k in range(n_dots)],
        "fraction_weight_lt_0.01": [
            float((w_cat[:, k] < 0.01).double().mean()) for k in range(n_dots)],
        "gamma_mean": [float(v) / n_f for v in final["gamma_sum"].tolist()],
        "gamma_std": [
            math.sqrt(max(float(final["gamma_sq_sum"][k] / n_f
                             - (final["gamma_sum"][k] / n_f) ** 2), 0.0))
            for k in range(n_dots)],
        "predictive_entropy_dot": [
            float(v) / n_f for v in final["entropy_dot_sum"].tolist()],
        "max_prob_dot": [
            float(v) / n_f for v in final["maxprob_dot_sum"].tolist()],
        "nll_dot_correlation": nll_corr,
        "output_pair_js": (final["output_pair_js"]
                           / max(int(final["output_pair_count"]), 1)).tolist(),
        "output_argmax_agreement": (
            final["output_argmax_agree"]
            / max(int(final["output_pair_count"]), 1)).tolist(),
    })

    # ---- position-within-window / expansion-length profiles -----------
    cnt_pos = profile["cnt_pos"]
    chars_pos = profile["chars_pos_sum"]
    position_profile = {
        "n_positions": int(n_f),
        "count_by_pos": [int(v) for v in cnt_pos.tolist()],
        "chars_by_pos": [int(v) for v in chars_pos.tolist()],
        "bpc_by_pos": [
            (float(profile["nll_pos_sum"][i].item())
             / (math.log(2) * float(chars_pos[i].item()))
             if float(chars_pos[i].item()) > 0 else None)
            for i in range(context)
        ],
        "bpc_dot_by_pos": [
            [(float(profile["nll_dot_pos_sum"][i, kk].item())
              / (math.log(2) * float(chars_pos[i].item()))
              if float(chars_pos[i].item()) > 0 else None)
             for kk in range(n_dots)]
            for i in range(context)
        ],
        "mean_weight_by_pos": [
            [(float(profile["weight_pos_sum"][i, kk].item())
              / max(float(cnt_pos[i].item()), 1.0))
             for kk in range(n_dots)]
            for i in range(context)
        ],
    }
    chars_out = {}
    for k, rec in sorted(char_profile.items()):
        nn = int(rec["n"])
        chars_out[str(k)] = {
            "n_positions": nn,
            "n_chars": nn * int(k),
            "bpc": (float(rec["nll"]) / (math.log(2) * max(nn * int(k), 1))),
        }

    pool_variants = {
        k: _bpc(v, n_chars) for k, v in sorted(variant_nll.items())
    }
    pool_variants["trained_pool"] = final_routing["bpc_pool"]
    router_variants = {
        k: _bpc(v, n_chars) for k, v in sorted(router_variant_nll.items())
    }
    router_variants["trained_reference"] = final_routing["bpc_pool"]

    # ---- read summary --------------------------------------------------
    rc = max(int(read_acc["count"]), 1)
    read_out = {
        "n_positions": int(read_acc["count"]),
        "span": int(read_acc["span"]),
        "shared_query_single_read": bool(
            getattr(dots, "shared", False)),
        "bins": read_acc["bins"] or [],
        "bin_mass": ((read_acc["bin_mass"] / rc).tolist()
                     if read_acc["bin_mass"] is not None else []),
        "lag_mass": ((read_acc["lag_mass"] / rc).tolist()
                     if read_acc["lag_mass"] is not None else []),
        "entropy": (read_acc["entropy"] / rc).tolist(),
        "expected_lag": (read_acc["expected_lag"] / rc).tolist(),
        "top1_lag_mean": (read_acc["top1_lag_mean"] / rc).tolist(),
        "frac_top1_lag0": (read_acc["top1_lag0"] / rc).tolist(),
        "frac_top1_lag_le1": (read_acc["top1_lag_le1"] / rc).tolist(),
        "mass_lag_le1": (read_acc["mass_le1"] / rc).tolist(),
        "mass_lag_gt16": (read_acc["mass_gt16"] / rc).tolist(),
        "mass_lag_gt32": (read_acc["mass_gt32"] / rc).tolist(),
        "pairwise_js": (read_acc["js"] / rc).tolist(),
    }

    # ---- carry ablation ------------------------------------------------
    base_nll = final["nll_pool"]
    reset_nll = None
    try:
        with _reset_carry_each_position(dots):
            reset_nll = _eval_nll(model, batches, tau0, dev)
    except Exception as exc:  # pragma: no cover
        reset_nll = None
        carry_err = str(exc)
    else:
        carry_err = None
    carry_ablation = {
        "base_bpc": _bpc(base_nll, n_chars),
        "reset_each_position_bpc": (
            _bpc(reset_nll, n_chars) if reset_nll is not None else None),
        "delta_bpc_reset_minus_base": (
            _bpc(reset_nll - base_nll, n_chars)
            if reset_nll is not None else None),
        "error": carry_err,
    }

    cross_out = []
    for p in range(n_pair):
        cc = max(int(cross_pass["count"][p]), 1)
        cross_out.append({
            "pass_pair": [p + 1, p + 2],
            "mean_state_cosine": (
                cross_pass["state_cos"][p] / cc).tolist(),
            "mean_relative_state_change": (
                cross_pass["state_rel_diff"][p] / cc).tolist(),
            "n_positions": int(cross_pass["count"][p]),
        })

    return {
        "model": _param_summary(model, reg),
        "text": {
            "n_tokens": len(ids),
            "n_positions": int(n_counted),
            "n_chars": int(n_chars),
            "max_chars": max_chars,
            "seq_len": context,
        },
        "passes": passes_out,
        "final_pass": final_routing,
        "position_profile": position_profile,
        "char_length_profile": chars_out,
        "pool_variants_bpc": pool_variants,
        "router_variants_bpc": router_variants,
        "read": read_out,
        "state_between_passes": cross_out,
        "carry_ablation": carry_ablation,
    }


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ckpt-dir", required=True)
    ap.add_argument("--config", default="")
    ap.add_argument("--vocab", default="UBM/vocab_v3.json")
    ap.add_argument("--data", default="data/val.txt")
    ap.add_argument("--max-chars", type=int, default=0)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out", required=True)
    ap.add_argument("--skip-carry-ablation", action="store_true")
    args = ap.parse_args(argv)
    max_chars = None if args.max_chars in (0, -1) else args.max_chars
    r = load_run(args.ckpt_dir, args.config or None, args.vocab)
    text = Path(args.data).read_text(encoding="utf-8")
    result = analyze(r, text, max_chars=max_chars, device=args.device)
    if args.skip_carry_ablation:
        result["carry_ablation"] = {"skipped": True}
    result.update({
        "checkpoint": str(args.ckpt_dir),
        "config": str(args.config or "<config_used.json>"),
        "vocab": str(args.vocab),
        "best_step": int(r["best_step"]),
        "tau0": float(r["tau0"]),
    })
    result = _round_nested(result)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=1), encoding="utf-8")
    print(json.dumps(result, indent=1), flush=True)


if __name__ == "__main__":
    main()
