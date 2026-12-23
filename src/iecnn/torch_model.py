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
    prefix_recent: int = 2             # recent tagged phi vectors after the fold (2 = last+prev)
    merge_mode: str = "settlement"     # "settlement" or ablation "plain_average"
    share_dot_weights: bool = False    # diagnostic ablation only
    extra_write_threshold: float = 0.0  # voluntary extra claims need bid >= threshold
    read_temperature: float = 1.0      # <1 sharpens beliefs used for spot reads
    output_bias: bool = False          # per-dot vocabulary bias on q logits
    readout_skip: bool = False         # direct linear prefix->dot-claim readout skip
    prefix_lags: int = 0               # local lagged-token transforms in tagged phi
    prefix_conv_layers: int = 0        # extra causal conv layers after tagged phi
    prefix_conv_kernel: int = 3        # kernel size of extra causal conv layers
    prefix_conv_bidir: bool = False    # mix both prefix directions (prefix is fully known)
    prefix_pair_rank: int = 0          # low-rank projected token-pair pooling (0 disables)
    prefix_pair_out: int = 8           # output width appended for paired prefix features
    joint_mode: str = "factorized"     # "factorized", "mrf" or "chain" block joint readout
    chain_lags: int = 1                # previous block spots used by causal chain readout
    pair_per_dot: bool = False         # per-dot private pair maps averaged in joint logits
    chain_recurrent: bool = False      # causal bounded state over previous tokens in chain readout
    chain_hidden: int = 0              # recurrent chain state width (0 = embed_dim)
    prefix_recurrent: bool = False     # causal bounded scan over prefix token embeddings
    prefix_scan_hidden: int = 0        # prefix scan state width (0 = embed_dim)
    prefix_scan_init_scale: float = 0.5  # init gain for prefix scan recurrence matrix
    chain_rec_init_scale: float = 0.5  # init gain for chain recurrence matrix
    chain_unary_scale: float = 1.0     # scale on per-spot unary logp inside chain conditionals
    chain_ctx_every_step: bool = False  # re-inject prefix projection each chain step
    chain_prefix_residual: bool = False  # add prefix-state chain residual at every spot
    chain_prefix_step: bool = False    # advance chain state with last prefix token before spot 0
    chain_context: bool = False        # prefix-conditioned low-rank chain transitions
    chain_context_rank: int = 8        # rank of prefix x previous-token interaction

    @property
    def prefix_dim(self) -> int:
        if self.prefix_mode == "tagged":
            dim = (1 + self.prefix_recent) * self.embed_dim
            if self.prefix_recurrent:
                dim += self.embed_dim
            if self.prefix_pair_rank > 0:
                dim += self.prefix_pair_out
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
                     "writes_per_dot", "embed_dim", "hidden_dim", "stable_rounds",
                     "prefix_recent"):
            if getattr(self, name) < 1:
                raise ValueError(f"{name} must be >= 1")
        if self.prefix_mode == "tagged" and self.prefix_recent > self.prefix_window:
            raise ValueError("prefix_recent must be <= prefix_window")
        if self.focus_dim < -1:
            raise ValueError("focus_dim must be -1 or >= 0")
        if self.prefix_lags < 0:
            raise ValueError("prefix_lags must be >= 0")
        if self.prefix_lags >= self.prefix_window:
            raise ValueError("prefix_lags must be < prefix_window")
        if self.prefix_lags > 0 and self.prefix_mode != "tagged":
            raise ValueError("prefix_lags requires prefix_mode='tagged'")
        if self.prefix_conv_layers < 0:
            raise ValueError("prefix_conv_layers must be >= 0")
        if self.prefix_conv_kernel < 1:
            raise ValueError("prefix_conv_kernel must be >= 1")
        if self.prefix_conv_layers > 0 and self.prefix_mode != "tagged":
            raise ValueError("prefix_conv_layers requires prefix_mode='tagged'")
        if self.prefix_conv_layers > 0 and self.prefix_conv_kernel > self.prefix_window:
            raise ValueError("prefix_conv_kernel must be <= prefix_window")
        if self.prefix_conv_bidir and self.prefix_conv_layers == 0:
            raise ValueError("prefix_conv_bidir requires prefix_conv_layers > 0")
        if self.prefix_pair_rank < 0:
            raise ValueError("prefix_pair_rank must be >= 0")
        if self.prefix_pair_rank > 0:
            if self.prefix_pair_out < 1:
                raise ValueError("prefix_pair_out must be >= 1")
            if self.prefix_mode != "tagged":
                raise ValueError("prefix_pair_rank requires prefix_mode='tagged'")
        if self.num_dots * self.writes_per_dot < self.block_size:
            raise ValueError("coverage requires num_dots * writes_per_dot >= block_size")
        if not math.isfinite(float(self.read_temperature)) or self.read_temperature <= 0.0:
            raise ValueError("read_temperature must be finite and > 0")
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
        if self.joint_mode not in ("factorized", "mrf", "chain"):
            raise ValueError("joint_mode must be 'factorized', 'mrf' or 'chain'")
        if self.chain_lags < 0:
            raise ValueError("chain_lags must be >= 0")
        if (self.chain_lags == 0 and not self.chain_recurrent
                and not self.chain_context):
            raise ValueError("chain_lags=0 requires chain_recurrent or chain_context")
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
        if (not math.isfinite(float(self.chain_unary_scale))
                or self.chain_unary_scale <= 0.0):
            raise ValueError("chain_unary_scale must be finite and > 0")
        if self.chain_ctx_every_step and not self.chain_recurrent:
            raise ValueError("chain_ctx_every_step requires chain_recurrent=True")
        if self.chain_prefix_residual and not self.chain_recurrent:
            raise ValueError("chain_prefix_residual requires chain_recurrent=True")
        if self.chain_prefix_step and not self.chain_recurrent:
            raise ValueError("chain_prefix_step requires chain_recurrent=True")
        if self.chain_context and self.joint_mode != "chain":
            raise ValueError("chain_context requires joint_mode='chain'")
        if self.chain_context_rank < 1:
            raise ValueError("chain_context_rank must be >= 1")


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
        self.prefix_lag_w = (
            randn(P, cfg.prefix_lags, e, e, scale=0.5 / math.sqrt(e))
            if cfg.prefix_lags > 0 else None
        )
        self.prefix_conv_w = (
            randn(P, cfg.prefix_conv_layers, cfg.prefix_conv_kernel, e, e,
                  scale=0.5 / math.sqrt(max(1, e * cfg.prefix_conv_kernel)))
            if cfg.prefix_conv_layers > 0 else None
        )
        if cfg.prefix_pair_rank > 0:
            q = cfg.prefix_pair_rank
            self.prefix_pair_a = randn(
                P, e, q, scale=0.5 / math.sqrt(max(1, e))
            )
            self.prefix_pair_b = randn(
                P, q * q, cfg.prefix_pair_out,
                scale=0.5 / math.sqrt(max(1, q * q)),
            )
            self.prefix_pair_bias = nn.Parameter(torch.zeros(P, cfg.prefix_pair_out))
        else:
            self.prefix_pair_a = None
            self.prefix_pair_b = None
            self.prefix_pair_bias = None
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
        self.b_out = (
            nn.Parameter(torch.zeros(P, V)) if cfg.output_bias else None
        )
        self.W_skip = (
            nn.Parameter(torch.zeros(P, e, cfg.prefix_dim + e))
            if cfg.readout_skip else None
        )
        # Pairwise chain joint block readouts (joint_mode="mrf" or "chain").
        # The pair table is the mean of the dots' private symbol tables; only
        # the tiny boundary maps add parameters. Zero init makes the initial
        # joint equal the product of spot beliefs, then pair statistics are
        # learned. `mrf` uses undirected pair potentials with exact global Z;
        # `chain` uses causal conditional normalization p(y_s | y_{s-1}, x).
        if cfg.joint_mode == "mrf":
            if K > 1:
                shape = ((N, K - 1, e, e) if cfg.pair_per_dot
                         else (K - 1, e, e))
                self.pair_maps = nn.Parameter(torch.zeros(*shape))
            else:
                self.pair_maps = None
        elif cfg.joint_mode == "chain":
            if K > 1 and cfg.chain_lags > 0:
                shape = ((N, K - 1, cfg.chain_lags, e, e) if cfg.pair_per_dot
                         else (K - 1, cfg.chain_lags, e, e))
                self.pair_maps = nn.Parameter(torch.zeros(*shape))
            else:
                self.pair_maps = None
        else:
            self.pair_maps = None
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
        # Prefix-conditioned low-rank interaction between earlier target
        # tokens and the known prefix. For spot s and lag l, the previous
        # token embedding is projected with a dot-private map, multiplied by
        # a bounded prefix feature, and mapped back into an embedding-space
        # logit residual. The zero-initialized output map keeps the initial
        # law identical to the plain chain conditional; forward uses only the
        # prefix, while targets only select earlier tokens in loss/decode.
        if cfg.joint_mode == "chain" and cfg.chain_context and K > 1:
            r = cfg.chain_context_rank
            ctx_lags = max(1, cfg.chain_lags)
            self.chain_cond_a = randn(
                P, r, cfg.prefix_dim,
                scale=1.0 / math.sqrt(max(1, cfg.prefix_dim)),
            )
            self.chain_cond_b = randn(
                P, r, e, scale=1.0 / math.sqrt(max(1, e))
            )
            self.chain_cond_c = nn.Parameter(
                torch.zeros(P, K - 1, ctx_lags, r, e)
            )
        else:
            self.chain_cond_a = None
            self.chain_cond_b = None
            self.chain_cond_c = None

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
        prefix_lag_w = None
        if self.prefix_lag_w is not None:
            prefix_lag_w = (
                self.prefix_lag_w.expand(N, cfg.prefix_lags, e, e)
                if shared else self.prefix_lag_w
            )
        prefix_conv_w = None
        if self.prefix_conv_w is not None:
            prefix_conv_w = (
                self.prefix_conv_w.expand(
                    N, cfg.prefix_conv_layers, cfg.prefix_conv_kernel, e, e
                ) if shared else self.prefix_conv_w
            )
        prefix_pair_a = prefix_pair_b = prefix_pair_bias = None
        if self.prefix_pair_a is not None:
            q_pair = cfg.prefix_pair_rank
            prefix_pair_a = (
                self.prefix_pair_a.expand(N, e, q_pair)
                if shared else self.prefix_pair_a
            )
            prefix_pair_b = (
                self.prefix_pair_b.expand(N, q_pair * q_pair, cfg.prefix_pair_out)
                if shared else self.prefix_pair_b
            )
            prefix_pair_bias = (
                self.prefix_pair_bias.expand(N, cfg.prefix_pair_out)
                if shared else self.prefix_pair_bias
            )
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
        b_out = None
        if self.b_out is not None:
            b_out = self.b_out.expand(N, V) if shared else self.b_out
        W_skip = None
        if self.W_skip is not None:
            W_skip = (
                self.W_skip.expand(N, e, cfg.prefix_dim + e)
                if shared else self.W_skip
            )
        chain_cond_a = chain_cond_b = chain_cond_c = None
        if self.chain_cond_a is not None:
            r = self.chain_cond_a.shape[1]
            chain_cond_a = (
                self.chain_cond_a.expand(N, r, cfg.prefix_dim)
                if shared else self.chain_cond_a
            )
            chain_cond_b = (
                self.chain_cond_b.expand(N, r, e)
                if shared else self.chain_cond_b
            )
            chain_cond_c = (
                self.chain_cond_c.expand(N, K - 1, max(1, cfg.chain_lags), r, e)
                if shared else self.chain_cond_c
            )

        # ---- order-aware prefix summary per dot [B,N,prefix_dim]
        tok_emb = E[:, ids].permute(1, 0, 2, 3)  # [B,N,W,e]
        denom = mask.sum(dim=1).clamp(min=1.0).sqrt().view(B, 1, 1)
        if cfg.prefix_mode == "tagged":
            # Per-position nonlinear tagged features preserve order when pooled.
            # Optional causal local lag maps form order-sensitive token n-gram
            # features before the bounded nonlinearity (no token-mixing softmax).
            pre = tok_emb + prefix_tags.unsqueeze(0)
            if prefix_lag_w is not None:
                for lag in range(1, cfg.prefix_lags + 1):
                    shifted = torch.zeros_like(tok_emb)
                    shifted[:, :, lag:, :] = tok_emb[:, :, : W - lag, :]
                    shifted_mask = torch.zeros_like(mask)
                    shifted_mask[:, lag:] = mask[:, : W - lag]
                    lagged = torch.einsum(
                        "bnwe,nfe->bnwf", shifted, prefix_lag_w[:, lag - 1]
                    )
                    pre = pre + lagged * shifted_mask[:, None, :, None]
            phi = torch.tanh(pre) * mask[:, None, :, None]
            if prefix_conv_w is not None:
                # Nonlinear causal convolution stack over the per-position
                # tagged features (no softmax token mixing). Residual updates
                # preserve the initial phi features while adding local context.
                for layer_idx in range(cfg.prefix_conv_layers):
                    acc = torch.zeros_like(phi)
                    for lag in range(cfg.prefix_conv_kernel):
                        if lag == 0:
                            acc = acc + torch.einsum(
                                "bnwe,nfe->bnwf", phi,
                                prefix_conv_w[:, layer_idx, lag],
                            )
                            continue
                        src = torch.zeros_like(phi)
                        src[:, :, lag:, :] = phi[:, :, : W - lag, :]
                        acc = acc + torch.einsum(
                            "bnwe,nfe->bnwf", src,
                            prefix_conv_w[:, layer_idx, lag],
                        )
                        if cfg.prefix_conv_bidir:
                            # Prefix tokens are all known, so layers may mix
                            # both directions without any target information.
                            src = torch.zeros_like(phi)
                            src[:, :, : W - lag, :] = phi[:, :, lag:, :]
                            acc = acc + torch.einsum(
                                "bnwe,nfe->bnwf", src,
                                prefix_conv_w[:, layer_idx, lag],
                            )
                    phi = (phi + torch.tanh(acc)) * mask[:, None, :, None]
            fold = torch.tanh(phi.sum(dim=2) / denom)  # [B,N,e]
            positions = torch.arange(W, device=device).unsqueeze(0).expand(B, W)
            valid = mask > 0.5
            rank = valid.long().cumsum(dim=1)  # valid position count up to j
            length = valid.long().sum(dim=1, keepdim=True)
            recent = []
            for k in range(cfg.prefix_recent):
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
            if prefix_pair_a is not None:
                # Low-rank pooled pairwise interaction between masked
                # position-tagged prefix features (no query/key weights or
                # softmax mixing). Order enters through phi and position tags.
                q_pair = cfg.prefix_pair_rank
                u_pair = torch.einsum(
                    "bnwe,neq->bnwq", phi, prefix_pair_a
                ) * mask[:, None, :, None]
                s_pair = u_pair.sum(dim=2)  # [B,N,q]
                cross = (
                    torch.einsum("bnq,bnr->bnqr", s_pair, s_pair)
                    - torch.einsum("bnwq,bnwr->bnqr", u_pair, u_pair)
                )
                l_sq = mask.sum(dim=1).clamp(min=1.0).view(B, 1, 1, 1) ** 2
                cross = cross / l_sq
                pair_feat = torch.tanh(
                    torch.einsum(
                        "bnx,nxo->bno",
                        cross.reshape(B, N, q_pair * q_pair),
                        prefix_pair_b,
                    )
                    + prefix_pair_bias.unsqueeze(0)
                )
                prefix_repr = torch.cat([prefix_repr, pair_feat], dim=-1)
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

            def read_dist(beliefs: torch.Tensor) -> torch.Tensor:
                if cfg.read_temperature == 1.0:
                    return beliefs
                sharp = beliefs.clamp_min(eps).pow(1.0 / float(cfg.read_temperature))
                return sharp / sharp.sum(dim=-1, keepdim=True).clamp_min(eps)

            reads = torch.einsum("bkv,nve->bnke", read_dist(p), E)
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
            if W_skip is not None:
                # Direct linear shortcut from the dot's prefix summary and spot
                # tag to its claim vector g (residual around the tanh cell).
                suffix = torch.cat(
                    [
                        prefix_repr.unsqueeze(2).expand(B, N, K, cfg.prefix_dim),
                        spot_tags.unsqueeze(0).expand(B, N, K, e),
                    ],
                    dim=-1,
                )
                g = g + torch.einsum("bnkd,ned->bnke", suffix, W_skip)
            logits = torch.matmul(g, E.transpose(1, 2).unsqueeze(0))
            if b_out is not None:
                logits = logits + b_out.unsqueeze(0).unsqueeze(2)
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
                p_candidate = (prior + num) / (resistance + Wtot).clamp(min=eps).unsqueeze(-1)
                p_candidate = p_candidate / p_candidate.sum(dim=-1, keepdim=True).clamp(min=eps)
                delta_candidate = torch.where(
                    blank_prev,
                    torch.ones_like(Wtot),
                    (1.0 - torch.minimum(p_prev, p_candidate).sum(dim=-1)).clamp(0.0, 1.0),
                )
                sat_total = (resistance + Wtot) / (resistance + Wtot + 1.0)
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

            # ---- focus update [B,N,H]
            read_q = torch.einsum("bnsv,nve->bnse", q, E)  # [B,N,K,e]
            claim_vec = read_q + spot_tags.unsqueeze(0)
            claim_weighted = claim_vec * claim_w.unsqueeze(-1)
            count = write_mask.sum(dim=2)  # [B,N]
            claim_summary = claim_weighted.sum(dim=2) / count.clamp(min=1.0).unsqueeze(-1)
            old_read = torch.einsum("bkv,nve->bnke", read_dist(p_prev), E) * filled_prev.to(dtype)[:, None, :, None]
            new_read = torch.einsum("bkv,nve->bnke", read_dist(p_new), E) * filled_new.to(dtype)[:, None, :, None]
            draft_change = (new_read - old_read).mean(dim=2)  # [B,N,e]
            if h is not None:
                h_new = torch.tanh(
                    torch.einsum("bnh,ngh->bng", h, A)
                    + torch.einsum("bne,nhe->bnh", claim_summary, Bmat)
                    + torch.einsum("bne,nhe->bnh", draft_change, C)
                    + b_focus.unsqueeze(0)
                )
            else:
                h_new = None

            histories.append({
                "q": q, "conf": conf, "bid": bid,
                "write_mask": write_mask,
                "write_mask_st": write_mask_st,
                "unresolved": unresolved,
            })
            p, u, c, streak, settled, filled, h = (
                p_new, u_new, c_new, streak_new, settled_new, filled_new, h_new
            )

        joint: Optional[dict[str, torch.Tensor]] = None
        if cfg.joint_mode == "mrf":
            unary_logp = torch.log(p.clamp_min(eps))  # [B,K,V]
            if K > 1 and self.pair_maps is not None:
                # Rank-e bilinear pair potential from the dots' symbol tables.
                # With pair_per_dot, average N private rank-e potentials, so
                # the resulting transition can have rank up to N*e.
                if cfg.pair_per_dot:
                    e_pair = E  # [N,V,e]
                    pair_pot = torch.einsum(
                        "nvi,nsij,nuj->svu", E, self.pair_maps, E
                    ) / float(N)
                else:
                    e_pair = E.mean(dim=0)  # [V,e]
                    pair_pot = torch.einsum(
                        "vi,sij,uj->svu", e_pair, self.pair_maps, e_pair
                    )  # [K-1,V,V] shared across batch
                logf = unary_logp[:, 0, :]  # [B,V]
                for s in range(K - 1):
                    logf = (
                        torch.logsumexp(
                            logf.unsqueeze(2) + pair_pot[s].unsqueeze(0), dim=1
                        )
                        + unary_logp[:, s + 1, :]
                    )
                log_z = torch.logsumexp(logf, dim=-1)  # [B]
            else:
                e_pair = E.mean(dim=0)
                pair_pot = torch.zeros(
                    (0, V, V), device=device, dtype=dtype
                )
                log_z = torch.logsumexp(unary_logp[:, 0, :], dim=-1)
            joint = {
                "mode": "mrf",
                "unary_logp": unary_logp,
                "e_pair": e_pair,
                "pair_pot": pair_pot,
                "pair_maps": self.pair_maps,
                "pair_per_dot": cfg.pair_per_dot,
                "log_z": log_z,
            }
        elif cfg.joint_mode == "chain":
            unary_logp = torch.log(p.clamp_min(eps))  # [B,K,V]
            e_pair = E if cfg.pair_per_dot else E.mean(dim=0)
            joint = {
                "mode": "chain",
                "unary_logp": unary_logp,
                "e_pair": e_pair,
                "pair_maps": self.pair_maps,
                "pair_per_dot": cfg.pair_per_dot,
                "chain_e": E,                 # [N,V,e]
            }
            if cfg.chain_context and K > 1:
                # Prefix-only conditioned feature; no target enters forward.
                cond_feat = torch.tanh(
                    torch.einsum("bnf,nrf->bnr", prefix_repr, chain_cond_a)
                )
                joint.update({
                    "chain_cond_feat": cond_feat.permute(1, 0, 2),  # [N,B,r]
                    "chain_cond_b": chain_cond_b,  # [N,r,e]
                    "chain_cond_c": chain_cond_c,  # [N,K-1,lags,r,e]
                })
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
                    "chain_ctx_every_step": bool(cfg.chain_ctx_every_step),
                    "chain_prefix_residual": bool(cfg.chain_prefix_residual),
                    "chain_prefix_step": bool(cfg.chain_prefix_step),
                })
                valid_long = (mask > 0.5).long()
                pos = torch.arange(W, device=device).unsqueeze(0).expand(B, W)
                last_pos = (valid_long * pos).max(dim=1).values
                last_tok = torch.gather(ids, 1, last_pos.unsqueeze(1)).squeeze(1)
                joint["chain_last_prefix"] = last_tok
        if cfg.joint_mode == "chain" and joint is not None:
            joint["chain_unary_scale"] = float(cfg.chain_unary_scale)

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
    def _decode_mrf_block(
        unary_logp: torch.Tensor,
        pair_pot: torch.Tensor,
        *,
        temperature: float,
        generator: Optional[torch.Generator] = None,
    ) -> list[int]:
        """Exact MAP (temp<=0) or forward-message conditional sampling for MRF."""
        U = unary_logp.detach().to("cpu", dtype=torch.float32)
        P = pair_pot.detach().to("cpu", dtype=torch.float32)
        K, V = U.shape
        if K == 1:
            if temperature <= 0.0:
                return [int(U[0].argmax())]
            probs = torch.softmax(U[0] / float(temperature), dim=-1)
            return [int(torch.multinomial(probs, 1, generator=generator))]
        if temperature <= 0.0:
            # Viterbi MAP over the chain.
            delta = U[0].clone()
            back: list[torch.Tensor] = []
            for s in range(K - 1):
                scores = delta.unsqueeze(1) + P[s]  # [prev, next]
                best_val, best_idx = scores.max(dim=0)
                delta = best_val + U[s + 1]
                back.append(best_idx)
            seq = [0] * K
            seq[K - 1] = int(delta.argmax())
            for s in range(K - 2, -1, -1):
                seq[s] = int(back[s][seq[s + 1]])
            return seq
        # Tempered joint energy -> sequential conditional sampling using
        # backward messages (no targets involved).
        t = float(temperature)
        Ut, Pt = U / t, P / t
        back_msg: list[torch.Tensor] = [torch.zeros(V)] * K
        for s in range(K - 2, -1, -1):
            back_msg[s] = torch.logsumexp(
                Pt[s] + (Ut[s + 1] + back_msg[s + 1]).unsqueeze(0), dim=1
            )
        probs = torch.softmax(Ut[0] + back_msg[0], dim=-1)
        y = int(torch.multinomial(probs, 1, generator=generator))
        seq = [y]
        for s in range(1, K):
            logits = Pt[s - 1][y] + Ut[s] + back_msg[s]
            probs = torch.softmax(logits, dim=-1)
            y = int(torch.multinomial(probs, 1, generator=generator))
            seq.append(y)
        return seq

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
        per_dot = bool(joint.get("pair_per_dot", False))
        cond_c = joint.get("chain_cond_c")
        cond_on = cond_c is not None
        cond_b = cond_cpu = cond_feat = None
        if cond_on:
            cond_b = joint["chain_cond_b"].detach().to("cpu", dtype=torch.float32)
            cond_c = cond_c.detach().to("cpu", dtype=torch.float32)
            cond_feat = joint["chain_cond_feat"][:, 0, :].detach().to(
                "cpu", dtype=torch.float32
            )  # [N,r]
        K = int(U.shape[0])
        t = float(temperature)

        def pick(logits: torch.Tensor) -> int:
            if t <= 0.0:
                return int(logits.argmax())
            probs = torch.softmax(logits / t, dim=-1)
            return int(torch.multinomial(probs, 1, generator=generator))

        chain_lags = (
            int(P.shape[2]) if per_dot and P is not None
            else int(P.shape[1]) if P is not None else 0
        )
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
            ctx_proj = torch.einsum("nd,nrd->nr", pref, ctx)
            rec_state = torch.tanh(ctx_proj)
            ctx_every = bool(joint.get("chain_ctx_every_step", False))
        if cond_on:
            cond_e = joint["chain_e"].detach().to("cpu", dtype=torch.float32)
            cond_lags = int(cond_c.shape[2])
        unary_scale = float(joint.get("chain_unary_scale", 1.0))
        prefix_res = None
        if rec_on and bool(joint.get("chain_prefix_residual", False)):
            q0 = torch.einsum("nr,nre->ne", rec_state, rec_C)
            prefix_res = torch.einsum("ne,nve->nv", q0, rec_e).mean(dim=0)
        first_logits = U[0].clone() * unary_scale
        if prefix_res is not None:
            first_logits = first_logits + prefix_res
        if rec_on and bool(joint.get("chain_prefix_step", False)):
            last_tok = int(joint["chain_last_prefix"][0])
            prev_emb = rec_e[:, last_tok, :]
            rec_pre = (
                torch.einsum("nr,nrs->ns", rec_state, rec_A)
                + torch.einsum("ne,nes->ns", prev_emb, rec_B)
                + rec_b
            )
            if ctx_every:
                rec_pre = rec_pre + ctx_proj
            rec_state = torch.tanh(rec_pre)
            q = torch.einsum("nr,nre->ne", rec_state, rec_C)
            first_logits = first_logits + torch.einsum(
                "ne,nve->nv", q, rec_e
            ).mean(dim=0)
        seq = [pick(first_logits)]
        for s in range(1, K):
            logits = U[s].clone() * unary_scale
            if prefix_res is not None:
                logits = logits + prefix_res
            if rec_on:
                prev_emb = rec_e[:, seq[s - 1], :]  # [N,e]
                rec_pre = (
                    torch.einsum("nr,nrs->ns", rec_state, rec_A)
                    + torch.einsum("ne,nes->ns", prev_emb, rec_B)
                    + rec_b
                )
                if ctx_every:
                    rec_pre = rec_pre + ctx_proj
                rec_state = torch.tanh(rec_pre)
                q = torch.einsum("nr,nre->ne", rec_state, rec_C)
                logits = logits + torch.einsum("ne,nve->nv", q, rec_e).mean(dim=0)
            if P is not None:
                for lag in range(1, min(chain_lags, s) + 1):
                    if per_dot:
                        # E [N,V,e], P [N,K-1,lags,e,e]
                        left = torch.einsum(
                            "ne,ner->nr", E[:, seq[s - lag], :],
                            P[:, s - 1, lag - 1],
                        )
                        logits = logits + torch.einsum(
                            "nr,nvr->nv", left, E
                        ).mean(dim=0)
                    else:
                        left = torch.matmul(E[seq[s - lag]], P[s - 1, lag - 1])
                        logits = logits + torch.matmul(left, E.transpose(0, 1))
            if cond_on:
                for lag in range(1, min(cond_lags, s) + 1):
                    prev_emb = cond_e[:, seq[s - lag], :]  # [N,e]
                    prev_r = torch.einsum("ne,nre->nr", prev_emb, cond_b)
                    inter = prev_r * cond_feat
                    add = torch.einsum(
                        "nr,nre->ne", inter, cond_c[:, s - 1, lag - 1]
                    )
                    logits = logits + torch.einsum(
                        "ne,nve->nv", add, cond_e
                    ).mean(dim=0)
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
        if joint_mode in ("mrf", "chain") and temperature > 0.0:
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
                if joint_mode in ("mrf", "chain") and out.get("joint") is not None:
                    joint = out["joint"]
                    if joint_mode == "mrf":
                        block = self._decode_mrf_block(
                            joint["unary_logp"][0],
                            joint["pair_pot"],
                            temperature=float(temperature),
                            generator=cpu_gen if temperature > 0.0 else None,
                        )
                    else:
                        block = self._decode_chain_block(
                            joint,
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
