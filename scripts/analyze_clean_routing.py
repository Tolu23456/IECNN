"""Analyze routing in a trained clean-lane checkpoint (inference only).

Answers the questions raised by the clean baseline's low effective-dot count:

* Do earlier passes use more dots than the final pass?
* Is the final-pass collapse justified by per-dot quality at that pass?
* Does the router put weight on the dot with the lowest NLL at each position?
* How much would uniform / top-1 / top-2 / oracle pooling cost on the same
  final-pass logits (without changing earlier-pass state)?
* Which token classes each dot wins, and how much each dot is used when it is
  right vs wrong?

The analysis streams windows exactly like ``train.evaluate`` so it can run on
CPU without materializing ``[positions, dots, vocab]``.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from diagnostics.clean_lane import _build_batches
from diagnostics.clean_metrics import routing_summary_from_moments
from diagnostics.common import load_run, token_types
from models import consensus
from train.evaluate import prepare_text


def _bpc(nll: float, n_chars: int) -> float:
    return float(nll) / (math.log(2) * max(int(n_chars), 1))


def _quantiles(rows: torch.Tensor, qs=(0.01, 0.1, 0.5, 0.9, 0.99, 1.0)):
    if rows.numel() == 0:
        return {}
    q = torch.tensor(qs, dtype=rows.dtype)
    vals = torch.quantile(rows, q, dim=0)
    return {
        f"p{int(round(x * 100)):02d}": [round(float(v), 6) for v in vals[i]]
        for i, x in enumerate(qs)
    }


@torch.no_grad()
def analyze(model, ubm, text: str, config: dict, tau0: float,
            max_chars: int | None = None, device: str = "cpu") -> dict:
    dev = torch.device(device)
    model.to(dev).eval()
    ids, expand_len = prepare_text(ubm, text)
    context = int(config.get("data", {}).get("seq_len", 256) or 256)
    batches, n_counted, n_chars = _build_batches(
        ids, expand_len, context, 4, max_chars)
    chars_per_pos = [int(v) for v in expand_len[1:1 + n_counted]]
    n_dots = int(model.regions[-1].n_dots)
    n_passes = int(model.regions[-1].n_passes)

    # Per-pass moments.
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
    } for _ in range(n_passes)]
    pass_gates = [[] for _ in range(n_passes)]

    final_rows = {
        "w": [], "nll_dot": [], "best": [], "gate": [],
        "pooled_nll": [], "correct": [], "pooled_correct": [],
    }
    # Final-pass pool variants accumulated streaming.
    variant_nll = defaultdict(float)
    # Final-pass routing-quality counters.
    best_counts = torch.zeros(n_dots, dtype=torch.float64)
    gate_best = 0
    weight_on_best = 0.0
    rescue = torch.zeros(n_dots, dtype=torch.float64)
    best_but_pooled_wrong = torch.zeros(n_dots, dtype=torch.float64)
    type_stats = defaultdict(lambda: {
        "n": 0,
        "chars": 0,
        "weight": [0.0] * n_dots,
        "winner": [0] * n_dots,
        "nll_pool": 0.0,
        "nll_dot": [0.0] * n_dots,
    })

    pos_seen = 0
    for xs, ys, _L, take, _n_rows, _ntok in batches:
        x = torch.tensor(xs, dtype=torch.long, device=dev)
        y = torch.tensor(ys, dtype=torch.long, device=dev)
        out = model(x, tau0=tau0, floor=0.0)
        pp = out.get("per_pass_last_region") or []
        if len(pp) != n_passes:
            raise RuntimeError(
                f"expected {n_passes} passes, model returned {len(pp)}")
        yf = y.reshape(-1)[:take]
        batch_chars = chars_per_pos[pos_seen:pos_seen + take]
        pos_seen += int(take)
        for p, entry in enumerate(pp):
            log_pi = entry.get("log_pi")
            w = entry.get("weights")
            log_b = entry.get("log_b")
            if log_pi is None or w is None or log_b is None:
                raise RuntimeError(f"pass {p + 1} lacks log_pi/weights/log_b")
            dn = -log_pi.gather(
                -1, y.unsqueeze(-1).unsqueeze(-1).expand(
                    *y.shape, n_dots, 1)).squeeze(-1).reshape(-1, n_dots)[:take]
            wf = w.reshape(-1, n_dots)[:take].detach().float()
            nll_pool = -log_b.gather(
                2, y.unsqueeze(2)).squeeze(2).reshape(-1)[:take]
            st = pass_stats[p]
            wd = wf.double()
            st["n"] += int(take)
            st["sum_w"] += wd.sum(0).cpu()
            st["sum_w_sq"] += (wd * wd).sum(0).cpu()
            st["entropy"] += float(
                -(wd.clamp_min(1e-12).log() * wd).sum().item())
            st["eff_pos"] += float(
                (1.0 / (wd * wd).sum(-1).clamp_min(1e-12)).sum().item())
            st["nll_dot"] += dn.detach().double().sum(0).cpu()
            st["top1_dot"] += (log_pi.argmax(-1) ==
                               y.unsqueeze(-1)).reshape(-1, n_dots)[
                                   :take].detach().double().sum(0).cpu()
            gate_p = wf.argmax(-1)
            st["argmax"] += torch.bincount(
                gate_p.cpu(), minlength=n_dots).double()
            st["nll_pool"] += float(nll_pool.detach().double().sum().item())
            pass_gates[p].append(gate_p.cpu())

            if p != n_passes - 1:
                continue

            # ---- final-pass routing quality --------------------------------
            pooled_correct = (log_b.argmax(-1) == y).reshape(-1)[:take]
            dot_correct = (log_pi.argmax(-1) ==
                           y.unsqueeze(-1)).reshape(-1, n_dots)[:take]
            best = dn.argmin(-1)
            gate = gate_p
            best_counts += torch.bincount(
                best.cpu(), minlength=n_dots).double()
            gate_best += int((gate == best).sum().item())
            weight_on_best += float(
                wf.gather(1, best[:, None]).sum().item())
            rescue += ((dot_correct & ~pooled_correct[:, None])
                       .detach().double().sum(0).cpu())
            best_but_pooled_wrong += (
                ((best[:, None] == torch.arange(
                    n_dots, device=dev)) & ~pooled_correct[:, None])
                .detach().double().sum(0).cpu())

            # Same final-pass logits, different pooling rules.  These do not
            # change earlier-pass state; they isolate the router's choice.
            lp_f = log_pi.reshape(-1, n_dots, log_pi.shape[-1])[:take]
            uniform = torch.full_like(wf, 1.0 / n_dots)
            variant_nll["uniform"] += float(
                consensus.pool_log_linear(lp_f, uniform).gather(
                    1, yf[:, None]).squeeze(1).neg().sum().item())
            onehot = torch.zeros_like(wf)
            onehot.scatter_(1, gate[:, None], 1.0)
            variant_nll["gate_argmax"] += float(
                consensus.pool_log_linear(lp_f, onehot).gather(
                    1, yf[:, None]).squeeze(1).neg().sum().item())
            top2 = torch.zeros_like(wf)
            top2.scatter_(1, wf.topk(2, dim=-1).indices, 1.0)
            top2 = top2 / top2.sum(-1, keepdim=True)
            variant_nll["top2"] += float(
                consensus.pool_log_linear(lp_f, top2).gather(
                    1, yf[:, None]).squeeze(1).neg().sum().item())
            variant_nll["oracle_dot"] += float(
                dn.gather(1, best[:, None]).sum().item())

            final_rows["w"].append(wf.cpu())
            final_rows["nll_dot"].append(dn.detach().float().cpu())
            final_rows["best"].append(best.detach().cpu())
            final_rows["gate"].append(gate.detach().cpu())
            final_rows["pooled_nll"].append(nll_pool.detach().float().cpu())
            final_rows["correct"].append(dot_correct.detach().cpu())
            final_rows["pooled_correct"].append(pooled_correct.detach().cpu())

            # ---- token-class routing ---------------------------------------
            for i, typ in enumerate(token_types(ubm, yf.cpu())):
                rec = type_stats[typ]
                rec["n"] += 1
                rec["chars"] += int(batch_chars[i])
                row = wf[i].tolist()
                for k, v in enumerate(row):
                    rec["weight"][k] += float(v)
                rec["winner"][int(gate[i].item())] += 1
                rec["nll_pool"] += float(nll_pool[i].item())
                dn_i = dn[i].tolist()
                for k, v in enumerate(dn_i):
                    rec["nll_dot"][k] += float(v)

    # ---- assemble ---------------------------------------------------------
    final_gate = torch.cat(pass_gates[-1], 0)
    passes = []
    for p, st in enumerate(pass_stats):
        n = max(int(st["n"]), 1)
        summary = routing_summary_from_moments(
            n, st["sum_w"].tolist(), st["sum_w_sq"].tolist(),
            st["entropy"], st["eff_pos"])
        gp = torch.cat(pass_gates[p], 0)
        summary.update({
            "pass": p + 1,
            "bpc_pool": _bpc(st["nll_pool"], n_chars),
            "bpc_dot": [_bpc(float(v), n_chars)
                        for v in st["nll_dot"].tolist()],
            "top1_dot": [float(v) / n for v in st["top1_dot"].tolist()],
            "argmax_rate": [float(v) / n for v in st["argmax"].tolist()],
            "gate_agreement_with_final": float(
                (gp == final_gate).double().mean()) if n > 0 else 0.0,
        })
        passes.append(summary)

    w = torch.cat(final_rows["w"], 0)
    dn = torch.cat(final_rows["nll_dot"], 0)
    best = torch.cat(final_rows["best"], 0)
    gate = torch.cat(final_rows["gate"], 0)
    pooled_correct = torch.cat(final_rows["pooled_correct"], 0)
    correct = torch.cat(final_rows["correct"], 0)
    n = int(w.shape[0])
    weight_correct = torch.sum(
        w.double() * correct.double(), dim=0)
    weight_wrong = torch.sum(
        w.double() * (~correct).double(), dim=0)
    n_correct = correct.double().sum(0)
    n_wrong = (~correct).double().sum(0)

    final = {
        "n_positions": n,
        "n_chars": int(n_chars),
        "bpc_pool": _bpc(sum(float(t.double().sum().item())
                             for t in final_rows["pooled_nll"]),
                         n_chars),
        "bpc_dot": [_bpc(float(dn[:, k].double().sum()), n_chars)
                    for k in range(n_dots)],
        "top1_dot": [float(correct[:, k].double().mean()) for k in range(n_dots)],
        "pooled_top1": float(pooled_correct.double().mean()),
        "best_dot_counts": [int(v) for v in best_counts.tolist()],
        "best_dot_share": [float(v) / n for v in best_counts.tolist()],
        "gate_argmax_equals_best": gate_best / n,
        "weight_on_best_dot": weight_on_best / n,
        "uniform_weight": 1.0 / n_dots,
        "mean_weight_when_dot_correct": [
            float(weight_correct[k] / max(float(n_correct[k]), 1.0))
            for k in range(n_dots)],
        "mean_weight_when_dot_wrong": [
            float(weight_wrong[k] / max(float(n_wrong[k]), 1.0))
            for k in range(n_dots)],
        "rescue_positions": [int(v) for v in rescue.tolist()],
        "rescue_rate": [float(v) / n for v in rescue.tolist()],
        "best_but_pooled_wrong": [
            int(v) for v in best_but_pooled_wrong.tolist()],
        "weight_quantiles": _quantiles(w),
        "fraction_weight_gt_0.5": [
            float((w[:, k] > 0.5).double().mean()) for k in range(n_dots)],
        "fraction_weight_gt_0.1": [
            float((w[:, k] > 0.1).double().mean()) for k in range(n_dots)],
        "fraction_weight_lt_0.01": [
            float((w[:, k] < 0.01).double().mean()) for k in range(n_dots)],
    }

    variants = {k: _bpc(v, n_chars) for k, v in variant_nll.items()}
    variants["trained_pool"] = final["bpc_pool"]

    types_out = {}
    for typ, rec in sorted(type_stats.items()):
        cnt = max(rec["n"], 1)
        chars = max(rec["chars"], 1)
        types_out[typ] = {
            "n": rec["n"],
            "chars": rec["chars"],
            "mean_weight": [v / cnt for v in rec["weight"]],
            "winner_share": [v / cnt for v in rec["winner"]],
            "bpc_pool": _bpc(rec["nll_pool"], chars),
            "bpc_dot": [_bpc(v, chars) for v in rec["nll_dot"]],
        }

    return {
        "n_dots": n_dots,
        "n_passes": n_passes,
        "passes": passes,
        "final_pass": final,
        "final_pool_variants": variants,
        "token_types": types_out,
    }


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ckpt-dir", required=True)
    ap.add_argument("--config", default="",
                    help="optional config path; empty uses the checkpoint's "
                         "config_used.json")
    ap.add_argument("--vocab", default="UBM/vocab_v3.json")
    ap.add_argument("--data", default="data/val.txt")
    ap.add_argument("--max-chars", type=int, default=0)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    max_chars = None if args.max_chars in (0, -1) else args.max_chars

    r = load_run(args.ckpt_dir, args.config or None, args.vocab)
    text = Path(args.data).read_text(encoding="utf-8")
    result = analyze(r["model"], r["ubm"], text, r["config"],
                     tau0=float(r["tau0"]), max_chars=max_chars,
                     device=args.device)
    result.update({
        "checkpoint": str(args.ckpt_dir),
        "config": str(args.config or "<config_used.json>"),
        "vocab": str(args.vocab),
        "best_step": int(r["best_step"]),
        "tau0": float(r["tau0"]),
        "max_chars": max_chars,
    })
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=1), encoding="utf-8")
    print(json.dumps(result, indent=1), flush=True)


if __name__ == "__main__":
    main()
