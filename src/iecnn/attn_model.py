"""Unconstrained attention block LM (post-constraint-removal experiment).

This module is intentionally outside the frozen IECNN core bans: it uses
multi-head self-attention, residual MLP/FFN blocks, normalization layers and
modern transformer components. It is evaluated on the same matched enwik8
block protocol as the Transformer anchor: input ``[prefix_W, targets[:K-1]]``
and the last ``K`` logits are scored against ``targets[:K]``.

No-target-leakage invariant: every target position is causal over earlier
targets and the known prefix. Prefix positions may optionally attend
bidirectionally within the prefix only (the prefix is fully known), but never
to target tokens. Thus no future target can influence any earlier prediction.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from .devices import is_xla
from .ubm import END_ID, PAD_ID


@dataclass
class AttnLMConfig:
    vocab_size: int
    embed_dim: int = 36
    num_heads: int = 2
    num_layers: int = 2
    dim_feedforward: int = 96
    context_length: int = 15
    dropout: float = 0.0
    tie_embeddings: bool = True
    seed: int = 0
    norm: str = "rmsnorm"          # "layernorm" or "rmsnorm"
    pos: str = "rope"              # "learned", "rope" or "none"
    activation: str = "gelu"       # "gelu" or "swiglu"
    qk_norm: bool = False          # RMSNorm on per-head queries and keys
    embed_scale: bool = False      # scale token embeddings by sqrt(embed_dim)
    prefix_bidir: bool = False     # bidirectional attention within prefix only
    prefix_len: int = 0            # number of leading prefix positions (W)
    conv_kernel: int = 0           # causal depthwise residual conv (0 disables)
    bias: bool = True              # linear biases
    rope_theta: float = 10000.0
    bigram_rank: int = 0           # low-rank input-token bigram logit shortcut (0 off)
    output_bias: bool = False      # vocabulary logit bias
    layer_tie: bool = False        # reuse one attention block for all layers

    def validate(self) -> None:
        if self.vocab_size < 1:
            raise ValueError("vocab_size must be >= 1")
        for name in ("embed_dim", "num_heads", "num_layers", "dim_feedforward",
                     "context_length"):
            if int(getattr(self, name)) < 1:
                raise ValueError(f"{name} must be >= 1")
        if self.embed_dim % self.num_heads != 0:
            raise ValueError("embed_dim must be divisible by num_heads")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("dropout must be in [0,1)")
        if self.norm not in ("layernorm", "rmsnorm"):
            raise ValueError("norm must be 'layernorm' or 'rmsnorm'")
        if self.pos not in ("learned", "rope", "none"):
            raise ValueError("pos must be 'learned', 'rope' or 'none'")
        if self.activation not in ("gelu", "swiglu"):
            raise ValueError("activation must be 'gelu' or 'swiglu'")
        if self.pos == "rope":
            head_dim = self.embed_dim // self.num_heads
            if head_dim % 2 != 0:
                raise ValueError("pos='rope' requires even head_dim")
            if not math.isfinite(float(self.rope_theta)) or self.rope_theta <= 0.0:
                raise ValueError("rope_theta must be finite and > 0")
        if self.prefix_len < 0 or self.prefix_len > self.context_length:
            raise ValueError("prefix_len must be in [0, context_length]")
        if self.prefix_bidir and self.prefix_len < 1:
            raise ValueError("prefix_bidir requires prefix_len >= 1")
        if self.conv_kernel < 0:
            raise ValueError("conv_kernel must be >= 0")
        if self.bigram_rank < 0:
            raise ValueError("bigram_rank must be >= 0")


def attn_param_count(cfg: AttnLMConfig) -> int:
    """Exact parameter count without instantiating tensors."""
    cfg.validate()
    d, ff = int(cfg.embed_dim), int(cfg.dim_feedforward)
    norm_p = 2 * d if cfg.norm == "layernorm" else d
    total = cfg.vocab_size * d
    if not cfg.tie_embeddings:
        total += cfg.vocab_size * d
    if cfg.pos == "learned":
        total += cfg.context_length * d
    attn_p = 4 * d * d + (4 * d if cfg.bias else 0)
    if cfg.qk_norm:
        attn_p += 2 * (d // cfg.num_heads)
    if cfg.activation == "swiglu":
        mlp_p = 3 * d * ff + ((2 * ff + d) if cfg.bias else 0)
    else:
        mlp_p = 2 * d * ff + ((ff + d) if cfg.bias else 0)
    layer_p = 2 * norm_p + attn_p + mlp_p
    if cfg.conv_kernel > 1:
        layer_p += norm_p + d * cfg.conv_kernel + (d if cfg.bias else 0)
    total += (layer_p if cfg.layer_tie else cfg.num_layers * layer_p) + norm_p
    if cfg.bigram_rank > 0:
        total += (d + cfg.vocab_size) * cfg.bigram_rank
    if cfg.output_bias:
        total += cfg.vocab_size
    return total


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = float(eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rms = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return x * rms * self.weight


def _make_norm(kind: str, dim: int) -> nn.Module:
    if kind == "rmsnorm":
        return RMSNorm(dim)
    return nn.LayerNorm(dim)


def _rope_tables(max_len: int, head_dim: int, theta: float) -> tuple[torch.Tensor, torch.Tensor]:
    inv_freq = 1.0 / (
        float(theta) ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / float(head_dim))
    )
    pos = torch.arange(max_len, dtype=torch.float32)
    freqs = torch.outer(pos, inv_freq)
    return torch.cos(freqs), torch.sin(freqs)


def _apply_rope(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> torch.Tensor:
    """Rotate half-split pairs of ``x`` with shape [B,H,L,Dh]."""
    half = x.shape[-1] // 2
    x1, x2 = x[..., :half], x[..., half:]
    c = cos.unsqueeze(0).unsqueeze(0)  # [1,1,L,half]
    s = sin.unsqueeze(0).unsqueeze(0)
    return torch.cat([x1 * c - x2 * s, x1 * s + x2 * c], dim=-1)


class CausalSelfAttention(nn.Module):
    def __init__(self, cfg: AttnLMConfig) -> None:
        super().__init__()
        self.num_heads = int(cfg.num_heads)
        self.head_dim = int(cfg.embed_dim) // self.num_heads
        self.scale = 1.0 / math.sqrt(float(self.head_dim))
        self.qkv = nn.Linear(cfg.embed_dim, 3 * cfg.embed_dim, bias=cfg.bias)
        self.out = nn.Linear(cfg.embed_dim, cfg.embed_dim, bias=cfg.bias)
        self.q_norm = RMSNorm(self.head_dim) if cfg.qk_norm else None
        self.k_norm = RMSNorm(self.head_dim) if cfg.qk_norm else None
        self.dropout_p = float(cfg.dropout)
        self.use_rope = cfg.pos == "rope"
        if self.use_rope:
            cos, sin = _rope_tables(cfg.context_length, self.head_dim, cfg.rope_theta)
            self.register_buffer("_rope_cos", cos, persistent=False)
            self.register_buffer("_rope_sin", sin, persistent=False)
        else:
            self._rope_cos = None
            self._rope_sin = None

    def forward(self, x: torch.Tensor, allowed: torch.Tensor) -> torch.Tensor:
        B, L, d = x.shape
        qkv = self.qkv(x).reshape(B, L, 3, self.num_heads, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)  # [3,B,H,L,Dh]
        q, k, v = qkv[0], qkv[1], qkv[2]
        if self.use_rope:
            cos = self._rope_cos[:L]
            sin = self._rope_sin[:L]
            q = _apply_rope(q, cos, sin)
            k = _apply_rope(k, cos, sin)
        if self.q_norm is not None:
            q = self.q_norm(q)
            k = self.k_norm(k)
        scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale
        if allowed.dim() == 3:
            allowed = allowed.unsqueeze(1)  # [B,1,L,L]
        scores = scores.masked_fill(~allowed, torch.finfo(scores.dtype).min)
        att = torch.softmax(scores, dim=-1)
        if self.dropout_p > 0.0:
            att = F.dropout(att, p=self.dropout_p, training=self.training)
        y = torch.matmul(att, v)  # [B,H,L,Dh]
        y = y.permute(0, 2, 1, 3).reshape(B, L, d)
        return self.out(y)


class CausalDepthwiseConv(nn.Module):
    def __init__(self, dim: int, kernel: int, bias: bool) -> None:
        super().__init__()
        self.kernel = int(kernel)
        self.weight = nn.Parameter(torch.randn(dim, 1, kernel) * 0.02)
        self.bias = nn.Parameter(torch.zeros(dim)) if bias else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B,L,d] -> causal depthwise conv over time (left padding only).
        B, L, d = x.shape
        y = F.conv1d(
            x.transpose(1, 2),
            self.weight,
            self.bias,
            padding=self.kernel - 1,
            groups=d,
        )
        return y[..., :L].transpose(1, 2)


class FeedForward(nn.Module):
    def __init__(self, cfg: AttnLMConfig) -> None:
        super().__init__()
        d, ff = int(cfg.embed_dim), int(cfg.dim_feedforward)
        self.activation = cfg.activation
        if self.activation == "swiglu":
            self.w1 = nn.Linear(d, ff, bias=cfg.bias)
            self.w3 = nn.Linear(d, ff, bias=cfg.bias)
            self.w2 = nn.Linear(ff, d, bias=cfg.bias)
            self.fc1 = self.fc2 = None
        else:
            self.fc1 = nn.Linear(d, ff, bias=cfg.bias)
            self.fc2 = nn.Linear(ff, d, bias=cfg.bias)
            self.w1 = self.w3 = self.w2 = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.activation == "swiglu":
            return self.w2(F.silu(self.w1(x)) * self.w3(x))
        return self.fc2(F.gelu(self.fc1(x)))


class AttnBlock(nn.Module):
    def __init__(self, cfg: AttnLMConfig) -> None:
        super().__init__()
        d = int(cfg.embed_dim)
        self.norm1 = _make_norm(cfg.norm, d)
        self.attn = CausalSelfAttention(cfg)
        self.norm2 = _make_norm(cfg.norm, d)
        self.mlp = FeedForward(cfg)
        self.dropout_p = float(cfg.dropout)
        if cfg.conv_kernel > 1:
            self.conv_norm = _make_norm(cfg.norm, d)
            self.conv = CausalDepthwiseConv(d, cfg.conv_kernel, cfg.bias)
        else:
            self.conv_norm = None
            self.conv = None

    def forward(self, x: torch.Tensor, allowed: torch.Tensor,
                token_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        h = self.attn(self.norm1(x), allowed)
        if self.dropout_p > 0.0:
            h = F.dropout(h, p=self.dropout_p, training=self.training)
        x = x + h
        if self.conv is not None:
            cin = self.conv_norm(x)
            if token_mask is not None:
                cin = cin * token_mask.unsqueeze(-1)
            x = x + self.conv(cin)
        h = self.mlp(self.norm2(x))
        if self.dropout_p > 0.0:
            h = F.dropout(h, p=self.dropout_p, training=self.training)
        return x + h


class AttnLM(nn.Module):
    """Unconstrained causal attention block language model."""

    def __init__(self, cfg: AttnLMConfig) -> None:
        super().__init__()
        cfg.validate()
        self.cfg = cfg
        torch.manual_seed(cfg.seed)
        d = int(cfg.embed_dim)
        self.token_embedding = nn.Embedding(cfg.vocab_size, d)
        self.pos_embedding = (
            nn.Embedding(cfg.context_length, d) if cfg.pos == "learned" else None
        )
        if cfg.layer_tie:
            self.layers = nn.ModuleList([AttnBlock(cfg)])
        else:
            self.layers = nn.ModuleList([AttnBlock(cfg) for _ in range(cfg.num_layers)])
        self.final_norm = _make_norm(cfg.norm, d)
        self.head = nn.Linear(d, cfg.vocab_size, bias=False)
        if cfg.tie_embeddings:
            self.head.weight = self.token_embedding.weight
        if cfg.bigram_rank > 0:
            self.bigram_in = nn.Parameter(
                torch.randn(d, cfg.bigram_rank) / math.sqrt(float(d))
            )
            self.bigram_out = nn.Parameter(
                torch.zeros(cfg.vocab_size, cfg.bigram_rank)
            )
        else:
            self.bigram_in = None
            self.bigram_out = None
        self.out_bias = (
            nn.Parameter(torch.zeros(cfg.vocab_size)) if cfg.output_bias else None
        )
        self.dropout_p = float(cfg.dropout)
        L = int(cfg.context_length)
        idx = torch.arange(L)
        base = idx.unsqueeze(0) <= idx.unsqueeze(1)  # causal: query i, key j => j <= i
        if cfg.prefix_bidir:
            p = int(cfg.prefix_len)
            pref = (idx.unsqueeze(1) < p) & (idx.unsqueeze(0) < p)
            base = base | pref
        self.register_buffer("_allowed", base, persistent=False)
        self.register_buffer("_pos", torch.arange(L), persistent=False)
        self.register_buffer("_eye", torch.eye(L, dtype=torch.bool), persistent=False)

    def _mask(self, valid_mask: Optional[torch.Tensor], B: int, L: int,
              device: torch.device) -> torch.Tensor:
        base = self._allowed[:L, :L].unsqueeze(0)  # [1,L,L] (query i, key j)
        if valid_mask is None:
            return base.expand(B, L, L)
        if valid_mask.shape != (B, L):
            raise ValueError("valid_mask must match input_ids shape")
        valid = valid_mask.bool()
        # Invalid keys are masked; each query may still attend itself so a
        # fully padded query row cannot produce NaN.
        key_ok = valid.unsqueeze(1) | self._eye[:L, :L].unsqueeze(0)
        return base & key_ok

    def forward(
        self,
        input_ids: torch.Tensor,
        valid_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if input_ids.dim() != 2:
            raise ValueError("input_ids must have shape [B, L]")
        B, L = input_ids.shape
        if L > self.cfg.context_length:
            raise ValueError(
                f"sequence length {L} exceeds context_length {self.cfg.context_length}"
            )
        device = input_ids.device
        x = self.token_embedding(input_ids.long())
        if self.cfg.embed_scale:
            x = x * math.sqrt(float(self.cfg.embed_dim))
        if self.pos_embedding is not None:
            x = x + self.pos_embedding(self._pos[:L]).unsqueeze(0)
        if self.dropout_p > 0.0:
            x = F.dropout(x, p=self.dropout_p, training=self.training)
        allowed = self._mask(valid_mask, B, L, device)
        token_mask = (
            None if valid_mask is None
            else valid_mask.bool().to(dtype=x.dtype)
        )
        if self.cfg.layer_tie:
            for _ in range(self.cfg.num_layers):
                x = self.layers[0](x, allowed, token_mask)
        else:
            for layer in self.layers:
                x = layer(x, allowed, token_mask)
        x = self.final_norm(x)
        logits = self.head(x)
        if self.bigram_in is not None:
            raw_emb = self.token_embedding(input_ids.long())
            bg = torch.matmul(
                torch.matmul(raw_emb, self.bigram_in), self.bigram_out.transpose(0, 1)
            )
            logits = logits + bg
        if self.out_bias is not None:
            logits = logits + self.out_bias
        return logits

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
        """Standard causal next-token generation from a prompt."""
        if int(max_new_tokens) < 0:
            raise ValueError("max_new_tokens must be >= 0")
        if temperature < 0.0 or not math.isfinite(temperature):
            raise ValueError("temperature must be finite and >= 0")
        L = self.cfg.context_length
        device = next(self.parameters()).device
        stop = {int(x) for x in eos_ids}
        seq = [int(x) for x in prefix_ids]
        output: list[int] = []
        was_training = self.training
        self.eval()
        try:
            while len(output) < int(max_new_tokens):
                ids_cpu = torch.full((1, L), PAD_ID, dtype=torch.long)
                mask_cpu = torch.zeros((1, L), dtype=torch.float32)
                window = seq[-L:]
                if window:
                    ids_cpu[0, L - len(window):] = torch.tensor(window, dtype=torch.long)
                    mask_cpu[0, L - len(window):] = 1.0
                ids = ids_cpu.to(device)
                mask = mask_cpu.to(device)
                logits = self.forward(ids, mask)[0, -1]
                if temperature <= 0.0:
                    nxt = int(logits.argmax())
                else:
                    probs = torch.softmax(logits / float(temperature), dim=-1)
                    if is_xla(probs.device):
                        probs = probs.cpu()
                    nxt = int(torch.multinomial(probs, 1, generator=generator))
                output.append(nxt)
                seq.append(nxt)
                if nxt in stop:
                    return output
            return output
        finally:
            self.train(was_training)
