"""PyTorch implementation of IECNN v0 (docs/architecture.md + docs/learning.md).

Requires PyTorch (not installed on the local reference host). Mirrors the
pure-Python reference semantics: independent dots, coverage/top-m writes,
shared-mass settlement with freezing, focus updates, per-round claim records.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from .devices import is_xla
from .ubm import END_ID, PAD_ID
from .attn_blocks import (
    CausalChainAttention,
    PrefixLowRankAttention,
    chain_attn_next_logits,
)


def _batched_write_mask(
    bid: torch.Tensor,
    unresolved: torch.Tensor,
    writes_per_dot: int,
    extra_write_threshold: float = 0.0,
) -> torch.Tensor:
    """Deterministic batched coverage matching + voluntary extras on device.

    Uses only tensor ops (no ``.cpu()``/item syncs) so it runs on GPU. Required
    claims are matched hardest-spot-first to the best available dot slot, with
    deterministic tie-breaks (lower spot, then lower dot/slot). Remaining slots
    are filled with each dot's best unresolved unclaimed spot whose bid is at
    least ``extra_write_threshold``. Returns a detached binary [B,N,K] mask.
    """
    B, N, K = bid.shape
    device = bid.device
    dtype = bid.dtype
    # Exact fast path: one dot with at least K write slots selects every
    # unresolved spot as a required coverage claim (the only dot is already
    # assigned every unresolved spot, so extras cannot add anything).
    if N == 1 and writes_per_dot >= K:
        return unresolved.to(dtype).unsqueeze(1)
    writes = torch.zeros_like(bid)
    remaining = unresolved.bool().clone()
    slots = N * writes_per_dot
    slot_available = torch.ones((B, slots), device=device, dtype=torch.bool)
    slot_dot = torch.arange(slots, device=device) // writes_per_dot
    neg_inf = torch.finfo(dtype).min
    scores = bid.masked_fill(~unresolved.bool().unsqueeze(1), neg_inf)
    inf = torch.full_like(scores[:, 0, :], float("inf"))

    # Required coverage: one claim per unresolved spot.
    for _ in range(K):
        spot_max = scores.max(dim=1).values  # [B,K]
        key = torch.where(remaining, spot_max, inf)
        spot = key.argmin(dim=1)  # [B], lowest spot index breaks ties
        has_remaining = remaining.any(dim=1)  # [B]
        bid_spot = torch.gather(
            bid.transpose(1, 2), 1,
            spot.view(B, 1, 1).expand(B, 1, N),
        ).squeeze(1)  # [B,N]
        slot_scores = bid_spot[:, slot_dot].masked_fill(~slot_available, neg_inf)
        slot = slot_scores.argmax(dim=1)  # [B], lowest slot index breaks ties
        slot_val = slot_scores.gather(1, slot.view(B, 1)).squeeze(1)
        valid = has_remaining & (slot_val > neg_inf)
        valid_f = valid.to(dtype)
        dots = slot_dot[slot]
        spot_oh = F.one_hot(spot, num_classes=K).to(dtype)
        dot_oh = F.one_hot(dots, num_classes=N).to(dtype)
        writes = writes + valid_f.view(B, 1, 1) * dot_oh.unsqueeze(2) * spot_oh.unsqueeze(1)
        slot_oh = F.one_hot(slot, num_classes=slots).bool()
        slot_available = slot_available & ~(slot_oh & valid.unsqueeze(1))
        remaining = remaining & ~(spot_oh.bool() & valid.unsqueeze(1))

    # Voluntary extras: fill remaining per-dot slots above the bid threshold.
    eligible = unresolved.bool().unsqueeze(1) & (bid >= float(extra_write_threshold))
    for _ in range(writes_per_dot):
        need = writes.sum(dim=2) < float(writes_per_dot)  # [B,N]
        cand = bid.masked_fill(~(eligible & (writes == 0)), neg_inf)
        cand = cand.masked_fill(~need.unsqueeze(-1), neg_inf)
        best_spot = cand.argmax(dim=-1)  # [B,N]
        best_val = cand.gather(-1, best_spot.unsqueeze(-1)).squeeze(-1)
        valid = need & (best_val > neg_inf)
        add = F.one_hot(best_spot, num_classes=K).to(dtype)
        writes = writes + add * valid.to(dtype).unsqueeze(-1)
    return writes


@dataclass
class IECNNConfig:
    vocab_size: int
    num_dots: int = 8
    block_size: int = 8
    prefix_window: int = 32
    max_rounds: int = 4
    writes_per_dot: int = 1
    embed_dim: int = 32
    hidden_dim: int = 48
    focus_dim: int = -1                # focus-state width (0 disables focus; -1 = hidden_dim)
    support_threshold: float = 0.55
    conflict_threshold: float = 0.35
    change_threshold: float = 0.05
    stable_rounds: int = 2
    seed: int = 0
    prefix_mode: str = "tagged"        # "tagged" order-aware or "sum" legacy ablation
    merge_mode: str = "settlement"     # "settlement" or ablation "plain_average"
    share_dot_weights: bool = False    # diagnostic ablation only
    extra_write_threshold: float = 0.0  # voluntary extra claims need bid >= threshold
    joint_mode: str = "factorized"     # "factorized" or "chain" block joint readout
    chain_lags: int = 1                # previous block spots used by causal chain readout
    chain_recurrent: bool = False      # causal bounded state over previous tokens in chain readout
    chain_hidden: int = 0              # recurrent chain state width (0 = embed_dim)
    prefix_recurrent: bool = False     # causal bounded scan over prefix token embeddings
    prefix_scan_hidden: int = 0        # prefix scan state width (0 = embed_dim)
    prefix_scan_init_scale: float = 0.5  # init gain for prefix scan recurrence matrix
    # Unconstrained experiment only: low-rank per-dot attention over the known
    # prefix tokens before the documented tagged summary pools them.
    prefix_attn: bool = False
    prefix_attn_rank: int = 16
    prefix_attn_heads: int = 2
    prefix_attn_bidir: bool = True
    chain_rec_init_scale: float = 0.5  # init gain for chain recurrence matrix
    chain_prefix_step: bool = False    # advance chain state with last prefix token before spot 0
    # Unconstrained hybrid experiment only: causal attention residual over
    # prefix tokens + already-observed targets, sharing the dots' embedding.
    chain_attn: bool = False
    chain_attn_layers: int = 2
    chain_attn_heads: int = 1
    chain_attn_ff: int = 64
    chain_attn_bias: bool = True
    chain_attn_gate_init: float = 1.0
    chain_attn_per_dot: bool = False  # per-dot private token tables in attention
    # Inject a target-free summary of the dots' final workspace state (mean
    # belief read + support/conflict/settled/filled/entropy stats) into the
    # causal chain queries at each spot. The read is computed in forward from
    # prefix-only workspace state; only the chain readout mixes it in.
    chain_attn_dot_ctx: bool = False
    chain_attn_dot_ctx_gate_init: float = 0.0
    # Unconstrained experiment only: per-dot parallel delta-rule fast-weight
    # associative memory over the block's own settled/unresolved spot beliefs.
    # lambda_init=0 reproduces the documented dot cell and settlement exactly.
    dfm_fast: bool = False
    dfm_rank: int = 8
    dfm_lambda_init: float = 0.0
    # Unconstrained experiment only: erase-then-settle (ETS) disagreement-gated
    # inertia. "none" is the documented settlement law; "scalar" applies
    # r_eff=r(1-eta*(1-O(p,m))); "vector" (C2) applies the per-token targeted
    # erase r_v=r(1-eta*(1-min(p,m)/max(p,m))) with P=sum_v r_v p_v in both
    # p' and u'. Fixed eta=0 reduces bit-identically to the documented law.
    ets_mode: str = "none"
    ets_eta_init: float = 0.0
    ets_learn_eta: bool = False

    @property
    def prefix_dim(self) -> int:
        if self.prefix_mode == "tagged":
            # fold + last + previous valid tagged prefix vectors, optionally
            # followed by the prefix-scan state.
            dim = 3 * self.embed_dim
            if self.prefix_recurrent:
                dim += self.embed_dim
            return dim
        return self.embed_dim

    @property
    def effective_focus_dim(self) -> int:
        return self.hidden_dim if self.focus_dim < 0 else self.focus_dim

    @property
    def view_dim(self) -> int:
        return (
            self.prefix_dim
            + (self.block_size + 4) * self.embed_dim
            + self.effective_focus_dim
            + 3 * self.block_size
            + 3
        )

    def validate(self) -> None:
        if self.vocab_size < 1:
            raise ValueError("vocab_size must be >= 1")
        for name in ("num_dots", "block_size", "prefix_window", "max_rounds",
                     "writes_per_dot", "embed_dim", "hidden_dim", "stable_rounds"):
            if getattr(self, name) < 1:
                raise ValueError(f"{name} must be >= 1")
        if self.focus_dim < -1:
            raise ValueError("focus_dim must be -1 or >= 0")
        if self.num_dots * self.writes_per_dot < self.block_size:
            raise ValueError("coverage requires num_dots * writes_per_dot >= block_size")
        for name in ("support_threshold", "conflict_threshold", "change_threshold"):
            val = getattr(self, name)
            if not 0.0 <= val <= 1.0:
                raise ValueError(f"{name} must be in [0,1]")
        if not 0.0 <= float(self.extra_write_threshold) <= 1.0:
            raise ValueError("extra_write_threshold must be in [0,1]")
        if self.prefix_mode not in ("tagged", "sum"):
            raise ValueError("prefix_mode must be 'tagged' or 'sum'")
        if self.merge_mode not in ("settlement", "plain_average"):
            raise ValueError("merge_mode must be 'settlement' or 'plain_average'")
        if self.joint_mode not in ("factorized", "chain"):
            raise ValueError("joint_mode must be 'factorized' or 'chain'")
        if self.chain_lags < 0:
            raise ValueError("chain_lags must be >= 0")
        if self.chain_lags == 0 and not self.chain_recurrent and not self.chain_attn:
            raise ValueError("chain_lags=0 requires chain_recurrent or chain_attn")
        if (self.joint_mode == "chain" and self.block_size > 1
                and self.chain_lags >= self.block_size):
            raise ValueError("chain_lags must be < block_size in chain mode")
        if self.chain_recurrent and self.joint_mode != "chain":
            raise ValueError("chain_recurrent requires joint_mode='chain'")
        if self.chain_hidden < 0:
            raise ValueError("chain_hidden must be >= 0")
        if self.chain_hidden > 0 and not self.chain_recurrent:
            raise ValueError("chain_hidden requires chain_recurrent=True")
        if self.prefix_recurrent and self.prefix_mode != "tagged":
            raise ValueError("prefix_recurrent requires prefix_mode='tagged'")
        if self.prefix_scan_hidden < 0:
            raise ValueError("prefix_scan_hidden must be >= 0")
        if self.prefix_scan_hidden > 0 and not self.prefix_recurrent:
            raise ValueError("prefix_scan_hidden requires prefix_recurrent=True")
        if (not math.isfinite(float(self.prefix_scan_init_scale))
                or self.prefix_scan_init_scale < 0.0):
            raise ValueError("prefix_scan_init_scale must be finite and >= 0")
        if (not math.isfinite(float(self.chain_rec_init_scale))
                or self.chain_rec_init_scale < 0.0):
            raise ValueError("chain_rec_init_scale must be finite and >= 0")
        if self.prefix_attn:
            if self.prefix_mode != "tagged":
                raise ValueError("prefix_attn requires prefix_mode='tagged'")
            if self.prefix_attn_rank < 1 or self.prefix_attn_heads < 1:
                raise ValueError("prefix_attn_rank and prefix_attn_heads must be >= 1")
            if self.prefix_attn_rank % self.prefix_attn_heads != 0:
                raise ValueError(
                    "prefix_attn_rank must be divisible by prefix_attn_heads"
                )
            if (self.prefix_attn_rank // self.prefix_attn_heads) % 2 != 0:
                raise ValueError("prefix_attn requires even head_dim for RoPE")
        if self.chain_prefix_step and not self.chain_recurrent:
            raise ValueError("chain_prefix_step requires chain_recurrent=True")
        if self.chain_attn:
            if self.joint_mode != "chain":
                raise ValueError("chain_attn requires joint_mode='chain'")
            for name in ("chain_attn_layers", "chain_attn_heads", "chain_attn_ff"):
                if int(getattr(self, name)) < 1:
                    raise ValueError(f"{name} must be >= 1")
            if self.embed_dim % self.chain_attn_heads != 0:
                raise ValueError("embed_dim must be divisible by chain_attn_heads")
            head_dim = self.embed_dim // self.chain_attn_heads
            if head_dim % 2 != 0:
                raise ValueError("chain_attn requires even head_dim for RoPE")
        if not math.isfinite(float(self.chain_attn_gate_init)):
            raise ValueError("chain_attn_gate_init must be finite")
        if self.chain_attn_per_dot and not self.chain_attn:
            raise ValueError("chain_attn_per_dot requires chain_attn=True")
        if self.chain_attn_dot_ctx and not self.chain_attn:
            raise ValueError("chain_attn_dot_ctx requires chain_attn=True")
        if not math.isfinite(float(self.chain_attn_dot_ctx_gate_init)):
            raise ValueError("chain_attn_dot_ctx_gate_init must be finite")
        if self.dfm_rank < 1:
            raise ValueError("dfm_rank must be >= 1")
        if not math.isfinite(float(self.dfm_lambda_init)):
            raise ValueError("dfm_lambda_init must be finite")
        if self.ets_mode not in ("none", "scalar", "vector"):
            raise ValueError("ets_mode must be one of none, scalar, vector")
        if not math.isfinite(float(self.ets_eta_init)):
            raise ValueError("ets_eta_init must be finite")


class IECNN(nn.Module):
    """Independent dot population operating on a joint block workspace."""

    def __init__(self, cfg: IECNNConfig) -> None:
        super().__init__()
        cfg.validate()
        self.cfg = cfg
        N, K, W, R = cfg.num_dots, cfg.block_size, cfg.prefix_window, cfg.max_rounds
        V, e, H, D = cfg.vocab_size, cfg.embed_dim, cfg.hidden_dim, cfg.view_dim
        P = 1 if cfg.share_dot_weights else N
        gen = torch.Generator().manual_seed(cfg.seed)

        def randn(*shape: int, scale: float = 1.0) -> nn.Parameter:
            return nn.Parameter(torch.randn(*shape, generator=gen) * scale)

        # Every dot has its own parameters; dimension 0 is the dot axis.
        # P=1 is only used by the shared-dot diagnostic ablation.
        self.E = randn(P, V, e, scale=0.3)
        self.prefix_tags = randn(P, W, e, scale=0.1)
        if cfg.prefix_recurrent:
            hp = cfg.prefix_scan_hidden if cfg.prefix_scan_hidden > 0 else e
            self.prefix_scan_A = randn(
                P, hp, hp, scale=cfg.prefix_scan_init_scale / math.sqrt(hp)
            )
            self.prefix_scan_B = randn(P, e, hp, scale=0.5 / math.sqrt(e))
            self.prefix_scan_b = nn.Parameter(torch.zeros(P, hp))
            self.prefix_scan_out = (
                randn(P, e, hp, scale=0.5 / math.sqrt(hp)) if hp != e else None
            )
        else:
            self.prefix_scan_A = None
            self.prefix_scan_B = None
            self.prefix_scan_b = None
            self.prefix_scan_out = None
        self.spot_tags = randn(P, K, e, scale=0.1)
        self.round_tags = randn(P, R, e, scale=0.1)
        self.W_in = randn(P, H, D, scale=1.0 / math.sqrt(D))
        self.b_in = nn.Parameter(torch.zeros(P, H))
        self.u_bid = randn(P, H, scale=1.0 / math.sqrt(H))
        self.b_bid = nn.Parameter(torch.zeros(P))
        self.u_conf = randn(P, H, scale=1.0 / math.sqrt(H))
        self.b_conf = nn.Parameter(torch.zeros(P))
        self.W_out = randn(P, e, H, scale=1.0 / math.sqrt(H))
        F = cfg.effective_focus_dim
        if F > 0:
            self.A = randn(P, F, F, scale=1.0 / math.sqrt(F))
            self.B = randn(P, F, e, scale=1.0 / math.sqrt(e))
            self.C = randn(P, F, e, scale=1.0 / math.sqrt(e))
            self.b_focus = nn.Parameter(torch.zeros(P, F))
        else:
            self.A = None
            self.B = None
            self.C = None
            self.b_focus = None
        # Pairwise causal chain joint block readout. The pair table is the
        # mean of the dots' private symbol tables; only the tiny boundary maps
        # add parameters. Zero init makes the initial chain equal the product
        # of spot beliefs, then pair statistics are learned.
        if cfg.joint_mode == "chain" and K > 1 and cfg.chain_lags > 0:
            self.pair_maps = nn.Parameter(
                torch.zeros(K - 1, cfg.chain_lags, e, e)
            )
        else:
            self.pair_maps = None
        # Optional delta-rule fast-weight dot memory (unconstrained experiment).
        # Keys/values get a small independent init so lambda lifts off zero;
        # lambda_init=0 makes the fast path output-identical to the base model.
        if cfg.dfm_fast:
            fin = e + 5
            self.dfm_W_k = randn(P, cfg.dfm_rank, fin, scale=0.05 / math.sqrt(fin))
            self.dfm_W_v = randn(P, e, fin, scale=0.05 / math.sqrt(fin))
            self.dfm_lambda = nn.Parameter(
                torch.full((P,), float(cfg.dfm_lambda_init))
            )
        else:
            self.dfm_W_k = None
            self.dfm_W_v = None
            self.dfm_lambda = None
        # Optional ETS/C2 disagreement gate (0 params for fixed eta, +1 for
        # a learned global eta; eta=0 fixed path is bit-identical to base).
        if cfg.ets_mode != "none" and cfg.ets_learn_eta:
            self.ets_eta = nn.Parameter(torch.tensor(float(cfg.ets_eta_init)))
        else:
            self.ets_eta = None
        # Optional causal recurrent state carried across the K-1 target-token
        # steps of the chain conditional law. It conditions each spot's
        # residual logits on the prefix context and earlier tokens; forward
        # never receives targets, and decoding calls this one step at a time.
        if cfg.joint_mode == "chain" and cfg.chain_recurrent and K > 1:
            rec_h = cfg.chain_hidden if cfg.chain_hidden > 0 else e
            self.chain_A = randn(P, rec_h, rec_h,
                                 scale=cfg.chain_rec_init_scale / math.sqrt(rec_h))
            self.chain_B = randn(P, e, rec_h, scale=0.5 / math.sqrt(e))
            self.chain_C = randn(P, rec_h, e,
                                 scale=0.5 / math.sqrt(rec_h))
            self.chain_b = nn.Parameter(torch.zeros(P, rec_h))
            self.chain_ctx = randn(
                P, rec_h, cfg.prefix_dim,
                scale=0.5 / math.sqrt(max(1, cfg.prefix_dim)),
            )
        else:
            self.chain_A = None
            self.chain_B = None
            self.chain_C = None
            self.chain_b = None
            self.chain_ctx = None
        if cfg.chain_attn:
            self.chain_attn_module = CausalChainAttention(
                dim=e,
                num_heads=cfg.chain_attn_heads,
                num_layers=cfg.chain_attn_layers,
                ff_dim=cfg.chain_attn_ff,
                max_len=W + K - 1,
                bias=cfg.chain_attn_bias,
                generator=gen,
                dot_ctx=cfg.chain_attn_dot_ctx,
                dot_ctx_gate_init=cfg.chain_attn_dot_ctx_gate_init,
            )
            self.chain_attn_gate = nn.Parameter(
                torch.tensor(float(cfg.chain_attn_gate_init))
            )
        else:
            self.chain_attn_module = None
            self.chain_attn_gate = None
        if cfg.prefix_attn:
            self.prefix_attn_module = PrefixLowRankAttention(
                num_param_groups=P,
                dim=e,
                rank=cfg.prefix_attn_rank,
                num_heads=cfg.prefix_attn_heads,
                max_len=W,
                bidirectional=cfg.prefix_attn_bidir,
                generator=gen,
            )
        else:
            self.prefix_attn_module = None

    def forward(
        self,
        prefix_ids: torch.Tensor,
        prefix_mask: Optional[torch.Tensor] = None,
    ) -> dict[str, Any]:
        """Run a block from a known prefix.

        prefix_ids: LongTensor [B, W] (left-padded with PAD=0).
        prefix_mask: optional 0/1 tensor [B, W], 1 = real prefix token.
        Target tokens are never accepted here.
        """
        cfg = self.cfg
        N, K, W, R, m = (
            cfg.num_dots, cfg.block_size, cfg.prefix_window,
            cfg.max_rounds, cfg.writes_per_dot,
        )
        V, e, H = cfg.vocab_size, cfg.embed_dim, cfg.hidden_dim
        if prefix_ids.dim() != 2 or prefix_ids.shape[1] != W:
            raise ValueError(f"prefix_ids must have shape [B, {W}]")
        B = prefix_ids.shape[0]
        device = prefix_ids.device
        dtype = self.E.dtype
        ids = prefix_ids.long()
        if prefix_mask is None:
            mask = (ids != 0).to(dtype)
        else:  # explicit validity mask
            if prefix_mask.shape != ids.shape:
                raise ValueError("prefix_mask must match prefix_ids shape")
            mask = prefix_mask.to(dtype)

        # For independent dots these are the parameters themselves; for the
        # shared-dot diagnostic they are broadcast views over one dot.
        shared = cfg.share_dot_weights
        E = self.E.expand(N, V, e) if shared else self.E
        prefix_tags = self.prefix_tags.expand(N, W, e) if shared else self.prefix_tags
        prefix_scan_A = prefix_scan_B = prefix_scan_b = prefix_scan_out = None
        if self.prefix_scan_A is not None:
            hp = self.prefix_scan_A.shape[1]
            prefix_scan_A = (
                self.prefix_scan_A.expand(N, hp, hp) if shared else self.prefix_scan_A
            )
            prefix_scan_B = (
                self.prefix_scan_B.expand(N, e, hp) if shared else self.prefix_scan_B
            )
            prefix_scan_b = (
                self.prefix_scan_b.expand(N, hp) if shared else self.prefix_scan_b
            )
            if self.prefix_scan_out is not None:
                prefix_scan_out = (
                    self.prefix_scan_out.expand(N, e, hp)
                    if shared else self.prefix_scan_out
                )
        spot_tags = self.spot_tags.expand(N, K, e) if shared else self.spot_tags
        round_tags = self.round_tags.expand(N, R, e) if shared else self.round_tags
        W_in = self.W_in.expand(N, H, cfg.view_dim) if shared else self.W_in
        b_in = self.b_in.expand(N, H) if shared else self.b_in
        u_bid = self.u_bid.expand(N, H) if shared else self.u_bid
        b_bid = self.b_bid.expand(N) if shared else self.b_bid
        u_conf = self.u_conf.expand(N, H) if shared else self.u_conf
        b_conf = self.b_conf.expand(N) if shared else self.b_conf
        W_out = self.W_out.expand(N, e, H) if shared else self.W_out
        F = cfg.effective_focus_dim
        A = Bmat = C = b_focus = None
        if F > 0:
            A = self.A.expand(N, F, F) if shared else self.A
            Bmat = self.B.expand(N, F, e) if shared else self.B
            C = self.C.expand(N, F, e) if shared else self.C
            b_focus = self.b_focus.expand(N, F) if shared else self.b_focus
        dfm_W_k = dfm_W_v = dfm_lambda = fast_mem = None
        if self.dfm_W_k is not None:
            dfm_W_k = self.dfm_W_k.expand(N, cfg.dfm_rank, e + 5) if shared else self.dfm_W_k
            dfm_W_v = self.dfm_W_v.expand(N, e, e + 5) if shared else self.dfm_W_v
            dfm_lambda = self.dfm_lambda.expand(N) if shared else self.dfm_lambda
            fast_mem = torch.zeros(
                (B, N, e, cfg.dfm_rank), device=device, dtype=dtype
            )

            def dfm_features(
                p_t: torch.Tensor,
                u_t: torch.Tensor,
                c_t: torch.Tensor,
                settled_t: torch.Tensor,
                filled_t: torch.Tensor,
            ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
                """Delta-rule keys, values and write strengths from prefix-only state."""
                reads_t = torch.einsum("bkv,nve->bnke", p_t, E)
                filled_d = filled_t.to(dtype)
                settled_d = settled_t.to(dtype)
                reads_t = reads_t * filled_d[:, None, :, None]
                p_safe = p_t.clamp_min(eps)
                ent = -(p_safe * p_safe.log()).sum(dim=-1) / math.log(max(2, V))
                stats = torch.stack(
                    [u_t, c_t, settled_d, filled_d, ent], dim=-1
                )  # [B,K,5]
                feat = torch.cat(
                    [reads_t, stats.unsqueeze(1).expand(B, N, K, 5)], dim=-1
                )  # [B,N,K,e+5]
                keys = torch.einsum("bnkf,nrf->bnkr", feat, dfm_W_k)
                vals = torch.einsum("bnkf,nef->bnke", feat, dfm_W_v)
                keys = keys * filled_d[:, None, :, None]
                # Settled spots write at strength 1; unresolved spots write
                # proportionally to their support u; blank spots write 0.
                beta = (settled_d + u_t * (1.0 - settled_d)) * filled_d
                return keys, vals, beta

        # ---- order-aware prefix summary per dot [B,N,prefix_dim]
        tok_emb = E[:, ids].permute(1, 0, 2, 3)  # [B,N,W,e]
        if self.prefix_attn_module is not None:
            tok_emb = self.prefix_attn_module(tok_emb, mask)
        denom = mask.sum(dim=1).clamp(min=1.0).sqrt().view(B, 1, 1)
        if cfg.prefix_mode == "tagged":
            # Per-position nonlinear tagged features preserve order when pooled.
            phi = torch.tanh(tok_emb + prefix_tags.unsqueeze(0)) * mask[:, None, :, None]
            fold = torch.tanh(phi.sum(dim=2) / denom)  # [B,N,e]
            valid = mask > 0.5
            rank = valid.long().cumsum(dim=1)  # valid position count up to j
            length = valid.long().sum(dim=1, keepdim=True)
            recent = []
            for k in range(2):
                # k=0 is the newest valid position, then previous, ...
                sel = valid & (rank == (length - k))
                vec = torch.einsum("bw,bnwe->bne", sel.to(dtype), phi)
                recent.append(vec)
            if cfg.prefix_recurrent:
                # Causal bounded scan over the known prefix tokens. It gives
                # each dot an order-sensitive running context beyond the
                # pooled fold/recent vectors; padding steps preserve state.
                # A wider state can be projected back to e before pooling.
                scan_h = torch.zeros(
                    (B, N, prefix_scan_A.shape[1]), device=device, dtype=dtype
                )
                for j in range(W):
                    scan_in = tok_emb[:, :, j, :] + prefix_tags[:, j, :].unsqueeze(0)
                    scan_next = torch.tanh(
                        torch.einsum("bnf,nfg->bng", scan_h, prefix_scan_A)
                        + torch.einsum("bne,nef->bnf", scan_in, prefix_scan_B)
                        + prefix_scan_b.unsqueeze(0)
                    )
                    active = (mask[:, j] > 0.5).view(B, 1, 1)
                    scan_h = torch.where(active, scan_next, scan_h)
                if prefix_scan_out is not None:
                    recent.append(torch.einsum("bnf,nef->bne", scan_h, prefix_scan_out))
                else:
                    recent.append(scan_h)
            prefix_repr = torch.cat([fold] + recent, dim=-1)
        else:
            # Legacy order-blind ablation: positional tags only add a per-length bias.
            tagged = (tok_emb + prefix_tags.unsqueeze(0)) * mask[:, None, :, None]
            prefix_repr = torch.tanh(tagged.sum(dim=2) / denom)  # [B,N,e]
        prefix_dim = prefix_repr.shape[-1]

        # ---- workspace state
        p = torch.full((B, K, V), 1.0 / V, device=device, dtype=dtype)
        u = torch.zeros(B, K, device=device, dtype=dtype)
        c = torch.zeros(B, K, device=device, dtype=dtype)
        streak = torch.zeros(B, K, device=device, dtype=torch.long)
        settled = torch.zeros(B, K, device=device, dtype=torch.bool)
        filled = torch.zeros(B, K, device=device, dtype=torch.bool)
        h = (
            torch.zeros(B, N, F, device=device, dtype=dtype)
            if F > 0 else None
        )
        histories: list[dict[str, torch.Tensor]] = []
        eps = 1e-12

        for r in range(R):
            p_prev, u_prev, c_prev = p, u, c
            filled_prev, settled_prev = filled, settled
            unresolved_bool = ~settled  # blank and filled-unsettled spots are both refinable
            unresolved = unresolved_bool.to(dtype)

            reads = torch.einsum("bkv,nve->bnke", p, E)
            reads = reads * filled.to(dtype)[:, None, :, None]
            status = torch.stack([u, c, settled.to(dtype)], dim=-1)  # [B,K,3]
            left = torch.zeros_like(reads)
            right = torch.zeros_like(reads)
            if K > 1:
                left[:, :, 1:, :] = reads[:, :, :-1, :]
                right[:, :, :-1, :] = reads[:, :, 1:, :]
            all_status = status.reshape(B, 1, 1, 3 * K).expand(B, N, K, 3 * K)

            parts = [
                prefix_repr.unsqueeze(2).expand(B, N, K, prefix_dim),
                reads.reshape(B, N, 1, K * e).expand(B, N, K, K * e),
                all_status,
                left.reshape(B, N, K, e),
                right.reshape(B, N, K, e),
                spot_tags.unsqueeze(0).expand(B, N, K, e),
                round_tags[:, r, :].unsqueeze(0).unsqueeze(2).expand(B, N, K, e),
            ]
            if h is not None:
                parts.append(h.unsqueeze(2).expand(B, N, K, F))
            parts.append(status.unsqueeze(1).expand(B, N, K, 3))
            view = torch.cat(parts, dim=-1)  # [B,N,K,D]
            z = torch.tanh(
                torch.matmul(view, W_in.transpose(1, 2).unsqueeze(0))
                + b_in.unsqueeze(0).unsqueeze(2)
            )
            bid = torch.sigmoid(
                (z * u_bid.unsqueeze(0).unsqueeze(2)).sum(dim=-1)
                + b_bid.unsqueeze(0).unsqueeze(-1)
            )
            conf = torch.sigmoid(
                (z * u_conf.unsqueeze(0).unsqueeze(2)).sum(dim=-1)
                + b_conf.unsqueeze(0).unsqueeze(-1)
            )
            g = torch.matmul(z, W_out.transpose(1, 2).unsqueeze(0))
            if fast_mem is not None and r > 0:
                # Parallel delta-rule fast-weight readout from previous round's
                # settled/unresolved workspace state (prefix-only, target-free).
                k_read, _, _ = dfm_features(
                    p_prev, u_prev, c_prev, settled_prev, filled_prev
                )
                g_fast = torch.einsum("bner,bnkr->bnke", fast_mem, k_read)
                g = g + dfm_lambda.view(1, N, 1, 1) * g_fast
            logits = torch.matmul(g, E.transpose(1, 2).unsqueeze(0))
            q = torch.softmax(logits, dim=-1)

            # ---- discrete coverage / top-m writes (batched on device)
            with torch.no_grad():
                write_mask = _batched_write_mask(
                    bid.detach(), unresolved_bool, m, cfg.extra_write_threshold
                )
            # Straight-through surrogate for the top-m/coverage write mask:
            # forward value is exactly write_mask; backward routes the write
            # gate to the bid of each selected (dot, spot) entry.
            write_mask_st = write_mask + write_mask * (bid - bid.detach())
            claim_w = write_mask_st * conf  # [B,N,K]
            Wtot = claim_w.sum(dim=1)  # [B,K]
            has_claims = Wtot > 0
            num = torch.einsum("bns,bnsv->bsv", claim_w, q)  # [B,K,V]
            collective = num / Wtot.clamp(min=eps).unsqueeze(-1)
            overlap = torch.minimum(q, collective.unsqueeze(1)).sum(dim=-1)  # [B,N,K]
            k_new = ((claim_w * (1.0 - overlap)).sum(dim=1) / Wtot.clamp(min=eps)).clamp(0.0, 1.0)

            blank_prev = ~filled_prev
            if cfg.merge_mode == "settlement":
                resistance = torch.where(blank_prev, torch.zeros_like(u_prev), u_prev * (1.0 - c_prev))
                prior = torch.where(blank_prev.unsqueeze(-1), torch.zeros_like(p_prev),
                                    resistance.unsqueeze(-1) * p_prev)
                eta = self.ets_eta if self.ets_eta is not None else float(cfg.ets_eta_init)
                ets_on = cfg.ets_mode != "none" and (
                    self.ets_eta is not None or cfg.ets_eta_init != 0.0
                )
                if ets_on:
                    if cfg.ets_mode == "scalar":
                        # ETS: scalar disagreement d = TV(p,m) = 1 - O(p,m).
                        d_ets = (1.0 - torch.minimum(p_prev, collective).sum(dim=-1)).clamp(0.0, 1.0)
                        r_eff = resistance * (1.0 - eta * d_ets)
                        total_ets = r_eff + Wtot
                        p_candidate = (
                            r_eff.unsqueeze(-1) * p_prev + num
                        ) / total_ets.clamp(min=eps).unsqueeze(-1)
                        sat_total = total_ets / (total_ets + 1.0)
                    else:
                        # C2: component-targeted erase with relative
                        # disagreement g_v = 1 - min/max (0/0 -> 0).
                        lo = torch.minimum(p_prev, collective)
                        hi = torch.maximum(p_prev, collective)
                        g_v = torch.where(
                            hi > 0,
                            1.0 - lo / hi.clamp(min=eps),
                            torch.zeros_like(lo),
                        ).clamp(0.0, 1.0)
                        d_ets = (1.0 - lo.sum(dim=-1)).clamp(0.0, 1.0)
                        r_v = resistance.unsqueeze(-1) * (1.0 - eta * g_v)
                        p_mass = (r_v * p_prev).sum(dim=-1)
                        total_ets = p_mass + Wtot
                        p_candidate = (r_v * p_prev + num) / total_ets.clamp(min=eps).unsqueeze(-1)
                        sat_total = total_ets / (total_ets + 1.0)
                else:
                    p_candidate = (prior + num) / (resistance + Wtot).clamp(min=eps).unsqueeze(-1)
                    sat_total = (resistance + Wtot) / (resistance + Wtot + 1.0)
                p_candidate = p_candidate / p_candidate.sum(dim=-1, keepdim=True).clamp(min=eps)
                delta_candidate = torch.where(
                    blank_prev,
                    torch.ones_like(Wtot),
                    (1.0 - torch.minimum(p_prev, p_candidate).sum(dim=-1)).clamp(0.0, 1.0),
                )
                u_candidate = (sat_total * (1.0 - k_new)).clamp(0.0, 1.0)
                c_candidate = k_new
            else:
                # Ablation: plain confidence-weighted averaging, no conflict or
                # inertia terms (docs/protocol.md).
                p_candidate = collective / collective.sum(dim=-1, keepdim=True).clamp(min=eps)
                delta_candidate = torch.where(
                    blank_prev,
                    torch.ones_like(Wtot),
                    (1.0 - torch.minimum(p_prev, p_candidate).sum(dim=-1)).clamp(0.0, 1.0),
                )
                u_candidate = (Wtot / (Wtot + 1.0)).clamp(0.0, 1.0)
                c_candidate = torch.zeros_like(k_new)
            update = has_claims & (~settled)

            p_new = torch.where(update.unsqueeze(-1), p_candidate, p_prev)
            u_new = torch.where(update, u_candidate, u_prev)
            c_new = torch.where(update, c_candidate, c_prev)
            filled_new = filled_prev | update
            stable_after = torch.where(
                update,
                (u_candidate >= cfg.support_threshold)
                & (c_candidate <= cfg.conflict_threshold)
                & (delta_candidate <= cfg.change_threshold),
                filled_prev
                & (u_prev >= cfg.support_threshold)
                & (c_prev <= cfg.conflict_threshold),
            )
            streak_new = torch.where(stable_after, streak + 1, torch.zeros_like(streak))
            settled_new = settled_prev | ((~settled_prev) & stable_after & (streak_new >= cfg.stable_rounds))

            # ---- focus update [B,N,H] (only when focus is enabled)
            if h is not None:
                read_q = torch.einsum("bnsv,nve->bnse", q, E)  # [B,N,K,e]
                claim_vec = read_q + spot_tags.unsqueeze(0)
                claim_weighted = claim_vec * claim_w.unsqueeze(-1)
                count = write_mask.sum(dim=2)  # [B,N]
                claim_summary = claim_weighted.sum(dim=2) / count.clamp(min=1.0).unsqueeze(-1)
                old_read = torch.einsum("bkv,nve->bnke", p_prev, E) * filled_prev.to(dtype)[:, None, :, None]
                new_read = torch.einsum("bkv,nve->bnke", p_new, E) * filled_new.to(dtype)[:, None, :, None]
                draft_change = (new_read - old_read).mean(dim=2)  # [B,N,e]
                h_new = torch.tanh(
                    torch.einsum("bnh,ngh->bng", h, A)
                    + torch.einsum("bne,nhe->bnh", claim_summary, Bmat)
                    + torch.einsum("bne,nhe->bnh", draft_change, C)
                    + b_focus.unsqueeze(0)
                )
            else:
                h_new = None

            hist_entry = {
                "q": q, "conf": conf, "bid": bid,
                "write_mask": write_mask,
                "write_mask_st": write_mask_st,
                "unresolved": unresolved,
            }
            if cfg.merge_mode == "settlement":
                hist_entry["resistance"] = resistance
                if ets_on:
                    hist_entry["ets_d"] = d_ets
            histories.append(hist_entry)
            p, u, c, streak, settled, filled, h = (
                p_new, u_new, c_new, streak_new, settled_new, filled_new, h_new
            )
            if fast_mem is not None:
                # Parallel delta-rule erase+add over K spots at once:
                # M <- M + sum_s beta_s (v_s - M k_s) k_s^T.
                k_w, v_w, beta_w = dfm_features(p, u, c, settled, filled)
                pred = torch.einsum("bner,bnkr->bnke", fast_mem, k_w)
                err = (v_w - pred) * beta_w[:, None, :, None]
                fast_mem = fast_mem + torch.einsum(
                    "bnke,bnkr->bner", err, k_w
                )

        joint: Optional[dict[str, torch.Tensor]] = None
        if cfg.joint_mode == "chain":
            unary_logp = torch.log(p.clamp_min(eps))  # [B,K,V]
            joint = {
                "mode": "chain",
                "unary_logp": unary_logp,
                "e_pair": E.mean(dim=0),  # [V,e]
                "chain_e": E,             # [N,V,e]
                "pair_maps": self.pair_maps,  # [K-1,L,e,e] or None
            }
            if fast_mem is not None:
                # Final associative readout modulates only unresolved filled
                # spots; settled beliefs stay frozen bit-identically.
                k_fin, _, _ = dfm_features(p, u, c, settled, filled)
                g_fin = torch.einsum("bner,bnkr->bnke", fast_mem, k_fin)
                res = torch.einsum(
                    "bnke,nve->bnkv", dfm_lambda.view(1, N, 1, 1) * g_fin, E
                ).mean(dim=1)  # [B,K,V]
                active = ((~settled) & filled).to(dtype)[:, :, None]
                joint["dfm_unary_res"] = res * active
            if cfg.chain_recurrent and K > 1:
                chain_A = self.chain_A
                chain_B = self.chain_B
                chain_C = self.chain_C
                chain_b = self.chain_b
                chain_ctx = self.chain_ctx
                if shared:
                    rec_h = chain_A.shape[1]
                    chain_A = chain_A.expand(N, rec_h, rec_h)
                    chain_B = chain_B.expand(N, e, rec_h)
                    chain_C = chain_C.expand(N, rec_h, e)
                    chain_b = chain_b.expand(N, rec_h)
                    chain_ctx = chain_ctx.expand(N, rec_h, cfg.prefix_dim)
                joint.update({
                    "chain_recurrent": True,
                    "chain_prefix": prefix_repr.permute(1, 0, 2),  # [N,B,prefix_dim]
                    "chain_A": chain_A,
                    "chain_B": chain_B,
                    "chain_C": chain_C,
                    "chain_b": chain_b,
                    "chain_ctx": chain_ctx,
                    "chain_prefix_step": bool(cfg.chain_prefix_step),
                })
                valid_long = (mask > 0.5).long()
                pos = torch.arange(W, device=device).unsqueeze(0).expand(B, W)
                last_pos = (valid_long * pos).max(dim=1).values
                last_tok = torch.gather(ids, 1, last_pos.unsqueeze(1)).squeeze(1)
                joint["chain_last_prefix"] = last_tok
            if cfg.chain_attn:
                # The attention residual is evaluated only in loss/decoding
                # with causal target context; forward stores only prefix-only
                # inputs and model parameters, never any target.
                joint["attn_chain"] = True
                joint["attn_prefix_ids"] = ids
                joint["attn_prefix_mask"] = mask
                joint["attn_module"] = self.chain_attn_module
                joint["attn_per_dot"] = bool(cfg.chain_attn_per_dot)
                if cfg.chain_attn_per_dot:
                    # E is [N,V,e] (already expanded for the shared-dot
                    # ablation); each dot reads/writes its own token table.
                    joint["attn_token_embs"] = E
                else:
                    joint["attn_token_emb"] = (
                        self.E[0] if self.E.shape[0] == 1 else E.mean(dim=0)
                    )
                joint["attn_gate"] = self.chain_attn_gate
                if cfg.chain_attn_dot_ctx:
                    # Target-free workspace summary computed inside forward
                    # from prefix-only final beliefs/support/conflict/settled
                    # state; teacher/next logits inject it into the K scored
                    # query positions (never any target information).
                    reads_final = torch.einsum("bkv,nve->bnke", p, E)
                    reads_final = reads_final * filled.to(dtype)[:, None, :, None]
                    spot_read = reads_final.mean(dim=1)  # [B,K,e]
                    p_safe = p.clamp_min(eps)
                    ent = -(p_safe * p_safe.log()).sum(dim=-1)  # [B,K]
                    ent = ent / math.log(max(2, cfg.vocab_size))
                    spot_stats = torch.stack(
                        [
                            u,
                            c,
                            settled.to(dtype),
                            filled.to(dtype),
                            ent,
                        ],
                        dim=-1,
                    )  # [B,K,5]
                    joint["attn_dot_ctx"] = True
                    joint["attn_dot_spot_read"] = spot_read
                    joint["attn_dot_spot_stats"] = spot_stats
                else:
                    joint["attn_dot_ctx"] = False

        return {
            "final_beliefs": p,      # [B,K,V]
            "support": u,
            "conflict": c,
            "filled": filled,
            "settled": settled,
            "committed": p.argmax(dim=-1),  # [B,K]
            "histories": histories,
            "rounds_run": R,
            "joint": joint,
        }

    @staticmethod
    def _decode_chain_block(
        joint: dict[str, Any],
        *,
        temperature: float,
        generator: Optional[torch.Generator] = None,
    ) -> list[int]:
        """Exact causal chain decode from prefix-only joint factors."""
        U = joint["unary_logp"][0].detach().to("cpu", dtype=torch.float32)
        E = joint["e_pair"].detach().to("cpu", dtype=torch.float32)
        P = joint.get("pair_maps")
        P = None if P is None else P.detach().to("cpu", dtype=torch.float32)
        K = int(U.shape[0])
        t = float(temperature)

        def pick(logits: torch.Tensor) -> int:
            if t <= 0.0:
                return int(logits.argmax())
            probs = torch.softmax(logits / t, dim=-1)
            return int(torch.multinomial(probs, 1, generator=generator))

        chain_lags = int(P.shape[1]) if P is not None else 0
        rec_on = bool(joint.get("chain_recurrent", False))
        rec_state = None
        rec_e = rec_A = rec_B = rec_C = rec_b = None
        if rec_on:
            rec_e = joint["chain_e"].detach().to("cpu", dtype=torch.float32)
            rec_A = joint["chain_A"].detach().to("cpu", dtype=torch.float32)
            rec_B = joint["chain_B"].detach().to("cpu", dtype=torch.float32)
            rec_C = joint["chain_C"].detach().to("cpu", dtype=torch.float32)
            rec_b = joint["chain_b"].detach().to("cpu", dtype=torch.float32)
            pref = joint["chain_prefix"][:, 0, :].detach().to("cpu", dtype=torch.float32)
            ctx = joint["chain_ctx"].detach().to("cpu", dtype=torch.float32)
            rec_state = torch.tanh(torch.einsum("nd,nrd->nr", pref, ctx))
        seq: list[int] = []
        for s in range(K):
            logits = U[s].clone()
            if rec_on:
                if s == 0:
                    if bool(joint.get("chain_prefix_step", False)):
                        last_tok = int(joint["chain_last_prefix"][0])
                        step_tok = torch.tensor([last_tok], dtype=torch.long)
                    else:
                        step_tok = None
                else:
                    step_tok = torch.tensor([seq[s - 1]], dtype=torch.long)
                if step_tok is not None:
                    prev_emb = rec_e[:, step_tok[0], :]  # [N,e]
                    rec_pre = (
                        torch.einsum("nr,nrs->ns", rec_state, rec_A)
                        + torch.einsum("ne,nes->ns", prev_emb, rec_B)
                        + rec_b
                    )
                    rec_state = torch.tanh(rec_pre)
                    q = torch.einsum("nr,nre->ne", rec_state, rec_C)
                    logits = logits + torch.einsum("ne,nve->nv", q, rec_e).mean(dim=0)
            if P is not None:
                for lag in range(1, min(chain_lags, s) + 1):
                    left = torch.matmul(E[seq[s - lag]], P[s - 1, lag - 1])
                    logits = logits + torch.matmul(left, E.transpose(0, 1))
            if bool(joint.get("attn_chain", False)):
                if seq:
                    prev_tokens = torch.tensor(
                        [seq], dtype=torch.long, device=joint["attn_prefix_ids"].device
                    )
                else:
                    prev_tokens = None
                res = chain_attn_next_logits(joint, prev_tokens).detach().to(
                    "cpu", dtype=torch.float32
                )
                gate = joint.get("attn_gate")
                if gate is not None:
                    res = res * gate.detach().to("cpu", dtype=torch.float32)
                logits = logits + res
            seq.append(pick(logits))
        return seq

    @torch.no_grad()
    def generate(
        self,
        prefix_ids: Sequence[int],
        max_new_tokens: int,
        *,
        eos_ids: Sequence[int] = (END_ID,),
        temperature: float = 0.0,
        generator: Optional[torch.Generator] = None,
    ) -> list[int]:
        """Generate block-by-block from a token prompt (docs/learning.md §6).

        Each block runs a fresh forward pass from the last ``prefix_window``
        tokens (focus resets automatically), takes the final ``block_size``
        spot beliefs, and appends all ``block_size`` committed/sampled tokens.
        ``temperature <= 0`` is deterministic argmax; otherwise tokens are
        independently sampled from each spot's normalized final belief.
        """
        if int(max_new_tokens) < 0:
            raise ValueError("max_new_tokens must be >= 0")
        if temperature < 0.0 or not math.isfinite(temperature):
            raise ValueError("temperature must be finite and >= 0")
        cfg = self.cfg
        W, K = cfg.prefix_window, cfg.block_size
        device = next(self.parameters()).device
        stop = {int(x) for x in eos_ids}
        seq = [int(x) for x in prefix_ids]
        output: list[int] = []
        was_training = self.training
        self.eval()
        joint_mode = cfg.joint_mode
        cpu_gen = None
        if joint_mode == "chain" and temperature > 0.0:
            cpu_gen = torch.Generator()
            cpu_gen.manual_seed(
                int(generator.initial_seed()) if generator is not None else 0
            )
        try:
            while len(output) < int(max_new_tokens):
                ids_cpu = torch.full((1, W), PAD_ID, dtype=torch.long)
                mask_cpu = torch.zeros((1, W), dtype=torch.float32)
                window = seq[-W:]
                if window:
                    ids_cpu[0, W - len(window):] = torch.tensor(window, dtype=torch.long)
                    mask_cpu[0, W - len(window):] = 1.0
                ids = ids_cpu.to(device)
                mask = mask_cpu.to(device)
                out = self.forward(ids, mask)
                if joint_mode == "chain" and out.get("joint") is not None:
                    block = self._decode_chain_block(
                        out["joint"],
                        temperature=float(temperature),
                        generator=cpu_gen if temperature > 0.0 else None,
                    )
                elif temperature <= 0.0:
                    beliefs = out["final_beliefs"][0]  # [K,V]
                    block = beliefs.argmax(dim=-1).tolist()
                else:
                    beliefs = out["final_beliefs"][0]  # [K,V]
                    probs = beliefs.clamp_min(1e-12).pow(1.0 / temperature)
                    probs = probs / probs.sum(dim=-1, keepdim=True)
                    if is_xla(probs.device):
                        probs = probs.cpu()
                    block = torch.multinomial(probs, 1, generator=generator).squeeze(-1).tolist()
                for tok in block:
                    tok = int(tok)
                    output.append(tok)
                    seq.append(tok)
                    if tok in stop or len(output) >= int(max_new_tokens):
                        return output
            return output
        finally:
            self.train(was_training)
