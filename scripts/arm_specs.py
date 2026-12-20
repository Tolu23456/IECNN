"""Arm config builders shared by the A/B harness.

Kept free of module-level CLI/env parsing so importing a config does not run
an experiment.  `scripts/ab_small.py` wraps `iecnn` to inject its own `T`.

Only mechanisms that still exist in IECNN are exposed here.  Configs that
still request a removed shortcut fail loudly in `models.region`.
"""
from __future__ import annotations


def iecnn(cell="gru", lean=False, n_passes=3, n_dots=8, d_s=128, d=128,
          spans=(16,), read_mode="soft", head_mode="hidden",
          per_dot_logits=True, seclusion_topk=0, tau_seclusion=1.0,
          head_untied=False, cell_ln=False, k_residual=0, head_rank=0,
          state_carry=False, carry_chunk=8,
          d_q=16, d_v=32, head_post=0, head_post_layers=1, post_glu=False,
          interleave=False, read_ln=False, head_ln=False, read_heads=1,
          post_share="none", gate_agree=False, reread=0, reread_span=8,
          reread_spans=(), reread_dq=16, reread_dv=32,
          no_lag0=False, clean_mode=False, independent_dots=False,
          state_banks=1,
          fast_dot_math=True, cache_attention=True, share_pass_params=True,
          use_weights=True, pooling="log_linear", use_cross_region=False,
          dot_dropout=0.0, seq_len: int = 64):
    m = {
        "kind": "iecnn", "d": d, "d_q": d_q, "d_v": d_v, "d_s": d_s,
        "n_dots": n_dots, "n_regions": 1, "n_passes": n_passes,
        "spans": list(spans), "use_weights": use_weights,
        "pooling": pooling, "head_mode": head_mode,
        "read_mode": read_mode, "share_pass_params": share_pass_params,
        "use_cross_region": use_cross_region,
        "fast_dot_math": fast_dot_math, "cache_attention": cache_attention,
        "cell": cell, "head_last_only": lean,
        "per_dot_logits": per_dot_logits,
        "seclusion_topk": seclusion_topk, "tau_seclusion": tau_seclusion,
        "gate_agree": gate_agree,
        "no_lag0": no_lag0,
        "state_banks": state_banks,
        "head_untied": head_untied,
        "cell_ln": cell_ln,
        "k_residual": k_residual,
        "head_rank": head_rank,
        "state_carry": state_carry,
        "carry_chunk": carry_chunk,
        "head_post": head_post,
        "head_post_layers": head_post_layers,
        "post_glu": post_glu,
        "interleave": interleave,
        "read_ln": read_ln,
        "head_ln": head_ln,
        "read_heads": read_heads,
        "post_share": post_share,
        "reread": reread,
        "reread_span": reread_span,
        "reread_spans": tuple(reread_spans),
        "reread_dq": reread_dq,
        "reread_dv": reread_dv,
        "clean_mode": clean_mode,
        "independent_dots": independent_dots,
    }
    return {"model": m,
            "consensus": {"rho": 0.0, "kappa": 0.7},
            "training": {"compile_consensus": False,
                         "dot_dropout": dot_dropout},
            "data": {"seq_len": seq_len}}
