"""Unconstrained causal attention blocks for dot-based IECNN hybrids.

This module lives only on unconstrained experiment branches.  It supplies
RMSNorm, RoPE and a causal pre-norm Transformer block used as a residual
causal-chain readout on top of the dots' workspace beliefs.  The core IECNN
dots, workspace, write coverage, settlement/freezing and prefix/chain factors
remain in ``torch_model.py``; the attention readout conditions on already
observed previous targets only (never future targets).
"""
from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = float(eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rms = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return x * rms * self.weight


def _init_linear(
    in_features: int,
    out_features: int,
    *,
    bias: bool,
    generator: Optional[torch.Generator] = None,
) -> nn.Linear:
    lin = nn.Linear(in_features, out_features, bias=bias)
    with torch.no_grad():
        scale = 1.0 / math.sqrt(float(in_features))
        if generator is None:
            lin.weight.normal_(0.0, scale)
        else:
            lin.weight.copy_(
                torch.randn(out_features, in_features, generator=generator) * scale
            )
        if lin.bias is not None:
            lin.bias.zero_()
    return lin


def _rope_tables(
    max_len: int, head_dim: int, theta: float = 10000.0
) -> tuple[torch.Tensor, torch.Tensor]:
    inv_freq = 1.0 / (
        float(theta)
        ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / float(head_dim))
    )
    pos = torch.arange(max_len, dtype=torch.float32)
    freqs = torch.outer(pos, inv_freq)
    return torch.cos(freqs), torch.sin(freqs)


def _apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Apply half-split RoPE to ``x`` shaped [B, H, L, Dh]."""
    half = x.shape[-1] // 2
    x1, x2 = x[..., :half], x[..., half:]
    c = cos.unsqueeze(0).unsqueeze(0)  # [1,1,L,half]
    s = sin.unsqueeze(0).unsqueeze(0)
    return torch.cat([x1 * c - x2 * s, x1 * s + x2 * c], dim=-1)


class CausalAttnBlock(nn.Module):
    """Pre-norm causal self-attention + GELU FFN with RMSNorm and RoPE."""

    def __init__(
        self,
        dim: int,
        num_heads: int,
        ff_dim: int,
        max_len: int,
        *,
        bias: bool = True,
        generator: Optional[torch.Generator] = None,
    ) -> None:
        super().__init__()
        if dim % num_heads != 0:
            raise ValueError("dim must be divisible by num_heads")
        head_dim = dim // num_heads
        if head_dim % 2 != 0:
            raise ValueError("RoPE requires even head_dim")
        self.dim = int(dim)
        self.num_heads = int(num_heads)
        self.head_dim = int(head_dim)
        self.ff_dim = int(ff_dim)
        self.scale = 1.0 / math.sqrt(float(head_dim))
        self.norm1 = RMSNorm(dim)
        self.qkv = _init_linear(dim, 3 * dim, bias=bias, generator=generator)
        self.out = _init_linear(dim, dim, bias=bias, generator=generator)
        self.norm2 = RMSNorm(dim)
        self.fc1 = _init_linear(dim, ff_dim, bias=bias, generator=generator)
        self.fc2 = _init_linear(ff_dim, dim, bias=bias, generator=generator)
        cos, sin = _rope_tables(max_len, head_dim)
        self.register_buffer("_rope_cos", cos, persistent=False)
        self.register_buffer("_rope_sin", sin, persistent=False)

    def forward(self, x: torch.Tensor, allowed: torch.Tensor) -> torch.Tensor:
        B, L, d = x.shape
        y = self.norm1(x)
        qkv = self.qkv(y).reshape(B, L, 3, self.num_heads, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)  # [3,B,H,L,Dh]
        q, k, v = qkv[0], qkv[1], qkv[2]
        q = _apply_rope(q, self._rope_cos[:L], self._rope_sin[:L])
        k = _apply_rope(k, self._rope_cos[:L], self._rope_sin[:L])
        scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale
        if allowed.dim() == 3:
            allowed = allowed.unsqueeze(1)
        scores = scores.masked_fill(~allowed, torch.finfo(scores.dtype).min)
        att = torch.softmax(scores, dim=-1)
        h = torch.matmul(att, v).permute(0, 2, 1, 3).reshape(B, L, d)
        x = x + self.out(h)
        x = x + self.fc2(F.gelu(self.fc1(self.norm2(x))))
        return x


class CausalChainAttention(nn.Module):
    """Shared causal attention readout over prefix tokens + previous targets.

    Token embeddings and the tied output head are supplied by the dot
    embedding matrix, so this module only owns RMSNorm/RoPE/attention/FFN
    parameters.  It never runs in ``IECNN.forward``; it is evaluated in the
    losses/decoding only with targets/previous predictions as causal context.
    """

    def __init__(
        self,
        *,
        dim: int,
        num_heads: int,
        num_layers: int,
        ff_dim: int,
        max_len: int,
        bias: bool = True,
        generator: Optional[torch.Generator] = None,
        dot_ctx: bool = False,
        dot_ctx_gate_init: float = 0.0,
    ) -> None:
        super().__init__()
        self.dim = int(dim)
        self.max_len = int(max_len)
        self.dot_ctx = bool(dot_ctx)
        self.blocks = nn.ModuleList(
            [
                CausalAttnBlock(
                    dim, num_heads, ff_dim, max_len, bias=bias, generator=generator
                )
                for _ in range(num_layers)
            ]
        )
        self.final_norm = RMSNorm(dim)
        if self.dot_ctx:
            self.dot_ctx_gate = nn.Parameter(
                torch.tensor(float(dot_ctx_gate_init), dtype=torch.float32)
            )
            self.dot_ctx_stat_basis = nn.Parameter(torch.zeros(5, self.dim))
        else:
            self.dot_ctx_gate = None
            self.dot_ctx_stat_basis = None
        idx = torch.arange(self.max_len)
        causal = idx.unsqueeze(0) <= idx.unsqueeze(1)
        self.register_buffer("_causal", causal, persistent=False)
        self.register_buffer(
            "_eye", torch.eye(self.max_len, dtype=torch.bool), persistent=False
        )

    def _dot_spot_context(
        self, joint: dict, count: int
    ) -> Optional[torch.Tensor]:
        """Return [B,count,e] dot-workspace context for the last count spots."""
        if not joint.get("attn_dot_ctx", False):
            return None
        read = joint["attn_dot_spot_read"]  # [B,K,e]
        stats = joint["attn_dot_spot_stats"]  # [B,K,5]
        if count > int(read.shape[1]):
            raise ValueError("dot context count exceeds workspace block size")
        read = read[:, :count]
        stats = stats[:, :count]
        out = self.dot_ctx_gate.to(read.dtype) * read
        out = out + torch.einsum(
            "bkf,fe->bke", stats.to(read.dtype), self.dot_ctx_stat_basis.to(read.dtype)
        )
        return out

    def _add_spot_context(
        self, x: torch.Tensor, spot_context: Optional[torch.Tensor], batch: int
    ) -> torch.Tensor:
        if spot_context is None:
            return x
        if spot_context.dim() != 3:
            raise ValueError("spot_context must be [B,k,dim]")
        k, d = int(spot_context.shape[1]), int(spot_context.shape[2])
        if spot_context.shape[0] != batch or d != x.shape[-1] or k > x.shape[1]:
            raise ValueError("spot_context shape does not match token sequence")
        return torch.cat([x[:, :-k], x[:, -k:] + spot_context], dim=1)

    def _hidden(
        self,
        token_ids: torch.Tensor,
        valid_mask: torch.Tensor,
        token_emb: torch.Tensor,
        spot_context: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Return normalized causal hidden states [B,L,dim] for ``token_ids``."""
        if token_ids.dim() != 2:
            raise ValueError("token_ids must have shape [B,L]")
        B, L = token_ids.shape
        if L > self.max_len:
            raise ValueError(f"sequence length {L} exceeds max_len {self.max_len}")
        if valid_mask.shape != token_ids.shape:
            raise ValueError("valid_mask must match token_ids shape")
        x = token_emb[token_ids.long()]
        x = self._add_spot_context(x, spot_context, B)
        valid = valid_mask.bool()
        causal = self._causal[:L, :L]
        eye = self._eye[:L, :L]
        # Invalid keys are masked for every query; the diagonal exception keeps
        # a fully padded row finite without leaking any invalid key content.
        allowed = causal.unsqueeze(0) & (valid.unsqueeze(1) | eye.unsqueeze(0))
        for block in self.blocks:
            x = block(x, allowed)
        return self.final_norm(x)

    def forward(
        self,
        token_ids: torch.Tensor,
        valid_mask: torch.Tensor,
        token_emb: torch.Tensor,
        out_slice: Optional[slice] = None,
        spot_context: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Return causal logits [B,L_out,V] for token sequence ``token_ids``.

        ``out_slice`` optionally restricts the final output projection (and
        returned positions) to a contiguous slice of the sequence; all
        earlier attention/FFN computation still sees the full causal prefix.
        ``spot_context`` optionally adds a target-free [B,k,dim] dot-workspace
        context to the last k query positions before the first block.
        """
        x = self._hidden(token_ids, valid_mask, token_emb, spot_context)
        if out_slice is not None:
            x = x[:, out_slice, :]
        return torch.matmul(x, token_emb.transpose(0, 1))

    def _hidden_per_dot(
        self,
        token_ids: torch.Tensor,
        valid_mask: torch.Tensor,
        token_embs: torch.Tensor,
        spot_context: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Return normalized causal hidden states [N,B,L,dim] per dot table."""
        if token_ids.dim() != 2:
            raise ValueError("token_ids must have shape [B,L]")
        if token_embs.dim() != 3:
            raise ValueError("token_embs must have shape [N,V,e]")
        B, L = token_ids.shape
        N, _, e = token_embs.shape
        if e != self.dim:
            raise ValueError("token_embs embedding dimension must equal model dim")
        if L > self.max_len:
            raise ValueError(f"sequence length {L} exceeds max_len {self.max_len}")
        if valid_mask.shape != token_ids.shape:
            raise ValueError("valid_mask must match token_ids shape")
        x = torch.stack(
            [token_embs[d][token_ids.long()] for d in range(N)], dim=0
        ).reshape(N * B, L, e)
        if spot_context is not None:
            x = self._add_spot_context(
                x, spot_context.repeat(N, 1, 1), N * B
            )
        valid = valid_mask.bool()
        causal = self._causal[:L, :L].unsqueeze(0)
        eye = self._eye[:L, :L].unsqueeze(0)
        # Invalid keys are masked for every query; the diagonal exception keeps
        # a fully padded row finite without leaking any invalid key content.
        allowed = causal & (valid.unsqueeze(1) | eye)  # [B,L,L]
        allowed = allowed.unsqueeze(0).expand(N, B, L, L).reshape(N * B, L, L)
        for block in self.blocks:
            x = block(x, allowed)
        return self.final_norm(x).reshape(N, B, L, e)

    def forward_per_dot(
        self,
        token_ids: torch.Tensor,
        valid_mask: torch.Tensor,
        token_embs: torch.Tensor,
        out_slice: Optional[slice] = None,
        spot_context: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Return causal logits [N,B,L_out,V], one stream per dot's token table.

        All dots share the same causal Transformer block parameters but embed
        sequence tokens through their own private ``E_d`` and tie their output
        heads to those same tables.  This costs no extra parameters and lets a
        multi-dot hybrid's dots specialise through their private embeddings.
        """
        x = self._hidden_per_dot(
            token_ids, valid_mask, token_embs, spot_context
        )
        if out_slice is not None:
            x = x[:, :, out_slice, :]
        return torch.einsum("nble,nve->nblv", x, token_embs)

    def _teacher_hidden(
        self,
        joint: dict,
        targets: torch.Tensor,
        prefix_len: int,
        block_size: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return (hidden [B,L,dim], seq [B,L], valid [B,L]) for teacher forcing.

        Computed once so target logits and optional dense prefix-auxiliary
        logits share the exact same causal transformer pass.
        """
        prefix = joint["attn_prefix_ids"]
        mask = joint["attn_prefix_mask"].bool()
        if block_size > 1:
            seq = torch.cat([prefix, targets[:, :-1]], dim=1)
            valid = torch.cat(
                [mask, torch.ones_like(targets[:, :-1], dtype=torch.bool)], dim=1
            )
        else:
            seq, valid = prefix, mask
        ctx = self._dot_spot_context(joint, block_size)
        if joint.get("attn_per_dot", False):
            hidden = self._hidden_per_dot(
                seq, valid, joint["attn_token_embs"], spot_context=ctx
            )  # [N,B,L,dim]
        else:
            hidden = self._hidden(
                seq, valid, joint["attn_token_emb"], spot_context=ctx
            )  # [B,L,dim]
        return hidden, seq, valid

    @staticmethod
    def _project_slices(
        joint: dict,
        hidden: torch.Tensor,
        slices: list[slice],
    ) -> list[torch.Tensor]:
        if joint.get("attn_per_dot", False):
            embs = joint["attn_token_embs"]  # [N,V,e]
            return [
                torch.einsum(
                    "nbld,nvd->nblv", hidden[:, :, sl, :], embs
                ).mean(dim=0)
                for sl in slices
            ]
        emb = joint["attn_token_emb"]  # [V,e]
        return [torch.matmul(hidden[:, sl, :], emb.transpose(0, 1)) for sl in slices]

    def teacher_logits(
        self,
        joint: dict,
        targets: torch.Tensor,
        prefix_len: int,
        block_size: int,
    ) -> torch.Tensor:
        """Residual logits [B,K,V] at the K scored next-token positions."""
        hidden, _, _ = self._teacher_hidden(
            joint, targets, prefix_len, block_size
        )
        start = prefix_len - 1
        return self._project_slices(
            joint, hidden, [slice(start, start + block_size)]
        )[0]

    def teacher_and_prefix_logits(
        self,
        joint: dict,
        targets: torch.Tensor,
        prefix_len: int,
        block_size: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return (target_logits, aux_logits, aux_targets, aux_valid).

        ``aux_logits [B,W-1,V]`` predict ``seq[:,1:W]`` (shifted prefix tokens)
        from strictly earlier causal hidden states. No target token enters any
        auxiliary position, and both projections share one transformer pass.
        """
        hidden, seq, valid = self._teacher_hidden(
            joint, targets, prefix_len, block_size
        )
        start = prefix_len - 1
        target_logits, aux_logits = self._project_slices(
            joint, hidden, [slice(start, start + block_size), slice(0, prefix_len - 1)]
        )
        aux_targets = seq[:, 1:prefix_len]
        aux_valid = valid[:, 1:prefix_len]
        return target_logits, aux_logits, aux_targets, aux_valid

    def next_logits(
        self,
        joint: dict,
        prev_tokens: Optional[torch.Tensor],
    ) -> torch.Tensor:
        """Residual logits [B,V] for the next spot given previous targets."""
        prefix = joint["attn_prefix_ids"]
        mask = joint["attn_prefix_mask"].bool()
        if prev_tokens is not None and prev_tokens.shape[1] > 0:
            seq = torch.cat([prefix, prev_tokens.long()], dim=1)
            valid = torch.cat(
                [
                    mask,
                    torch.ones_like(prev_tokens, dtype=torch.bool),
                ],
                dim=1,
            )
        else:
            seq, valid = prefix, mask
        last = seq.shape[1] - 1
        out_slice = slice(last, last + 1)
        prev_len = 0 if prev_tokens is None else int(prev_tokens.shape[1])
        ctx = self._dot_spot_context(joint, prev_len + 1)
        if joint.get("attn_per_dot", False):
            logits = self.forward_per_dot(
                seq, valid, joint["attn_token_embs"], out_slice=out_slice,
                spot_context=ctx,
            ).mean(dim=0)
        else:
            logits = self.forward(
                seq, valid, joint["attn_token_emb"], out_slice=out_slice,
                spot_context=ctx,
            )
        return logits[:, 0, :]


def chain_attn_teacher_logits(joint: dict, targets: torch.Tensor) -> torch.Tensor:
    return joint["attn_module"].teacher_logits(
        joint, targets, int(joint["attn_prefix_ids"].shape[1]), int(targets.shape[1])
    )


def chain_attn_teacher_and_prefix_logits(
    joint: dict, targets: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    return joint["attn_module"].teacher_and_prefix_logits(
        joint, targets, int(joint["attn_prefix_ids"].shape[1]), int(targets.shape[1])
    )


def chain_attn_next_logits(
    joint: dict, prev_tokens: Optional[torch.Tensor]
) -> torch.Tensor:
    return joint["attn_module"].next_logits(joint, prev_tokens)


class PrefixLowRankAttention(nn.Module):
    """Per-dot low-rank prefix token mixer (RMSNorm + RoPE + softmax attention).

    Applies one attention layer with residual around each dot's tagged prefix
    tokens.  Output projection is zero-initialized so enabling it initially
    matches the strict prefix summary while still receiving gradients.
    """

    def __init__(
        self,
        *,
        num_param_groups: int,
        dim: int,
        rank: int,
        num_heads: int,
        max_len: int,
        bidirectional: bool = False,
        generator: Optional[torch.Generator] = None,
    ) -> None:
        super().__init__()
        if rank < 1 or rank % num_heads != 0:
            raise ValueError("prefix_attn_rank must be divisible by prefix_attn_heads")
        head_dim = rank // num_heads
        if head_dim % 2 != 0:
            raise ValueError("prefix attention requires even head_dim for RoPE")
        self.num_param_groups = int(num_param_groups)
        self.dim = int(dim)
        self.rank = int(rank)
        self.num_heads = int(num_heads)
        self.head_dim = int(head_dim)
        self.bidirectional = bool(bidirectional)
        self.scale = 1.0 / math.sqrt(float(head_dim))
        gen = generator
        p = self.num_param_groups
        with torch.no_grad():
            self.norm = nn.Parameter(torch.ones(p, dim))
            scale = 1.0 / math.sqrt(float(dim))
            def proj(shape):
                if gen is None:
                    return nn.Parameter(torch.randn(*shape) * scale)
                return nn.Parameter(torch.randn(*shape, generator=gen) * scale)
            self.Wq = proj((p, dim, rank))
            self.Wk = proj((p, dim, rank))
            self.Wv = proj((p, dim, rank))
            self.Wo = nn.Parameter(torch.zeros(p, rank, dim))
        cos, sin = _rope_tables(max_len, head_dim)
        self.register_buffer("_rope_cos", cos, persistent=False)
        self.register_buffer("_rope_sin", sin, persistent=False)

    def forward(self, x: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        """Mix token states ``x`` shaped [B,N,L,e] within each dot."""
        B, N, L, e = x.shape
        if L > self._rope_cos.shape[0]:
            raise ValueError("prefix length exceeds prefix_attn max_len")
        if valid.shape != (B, L):
            raise ValueError("valid mask must have shape [B,L]")
        def pick(w: torch.Tensor) -> torch.Tensor:
            return w.expand(N, -1, -1) if w.shape[0] != N else w
        norm = pick(self.norm)
        rms = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
        xn = x * rms * norm.view(1, N, 1, e)
        q = torch.einsum("bnle,ner->bnlr", xn, pick(self.Wq))
        k = torch.einsum("bnle,ner->bnlr", xn, pick(self.Wk))
        v = torch.einsum("bnle,ner->bnlr", xn, pick(self.Wv))
        H = self.num_heads
        Dh = self.head_dim
        q = q.reshape(B, N, L, H, Dh).permute(0, 1, 3, 2, 4)  # [B,N,H,L,Dh]
        k = k.reshape(B, N, L, H, Dh).permute(0, 1, 3, 2, 4)
        v = v.reshape(B, N, L, H, Dh).permute(0, 1, 3, 2, 4)
        cos = self._rope_cos[:L].unsqueeze(0).unsqueeze(0).unsqueeze(0)
        sin = self._rope_sin[:L].unsqueeze(0).unsqueeze(0).unsqueeze(0)
        def rope(t: torch.Tensor) -> torch.Tensor:
            half = Dh // 2
            a, b = t[..., :half], t[..., half:]
            return torch.cat([a * cos - b * sin, a * sin + b * cos], dim=-1)
        q = rope(q)
        k = rope(k)
        scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale  # [B,N,H,L,L]
        idx = torch.arange(L, device=x.device)
        if self.bidirectional:
            allowed = torch.ones((L, L), device=x.device, dtype=torch.bool)
        else:
            allowed = idx.unsqueeze(0) <= idx.unsqueeze(1)
        valid_b = valid.bool()
        # Invalid keys are masked; diagonal exception prevents NaN rows.
        eye = torch.eye(L, device=x.device, dtype=torch.bool)
        allowed = allowed.unsqueeze(0) & (valid_b.unsqueeze(1) | eye.unsqueeze(0))
        scores = scores.masked_fill(~allowed[:, None, None, :, :],
                                    torch.finfo(scores.dtype).min)
        att = torch.softmax(scores, dim=-1)
        ctx = torch.matmul(att, v)  # [B,N,H,L,Dh]
        ctx = ctx.permute(0, 1, 3, 2, 4).reshape(B, N, L, self.rank)
        out = torch.einsum("bnlr,nre->bnle", ctx, pick(self.Wo))
        y = x + out
        return y * valid_b[:, None, :, None].to(x.dtype)
