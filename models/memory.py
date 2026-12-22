"""Shared fixed-window memory (spec 02).

Functional helpers; the learnable pieces (W_K, W_V, rel embedding, Proj_r +
LayerNorm for chaining) live in `Region` / `IECNN` and are passed in.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def banded_causal_mask(seq_len: int, span: int):
    """Boolean mask [T, T]: entry [t, j] is True iff j <= t and t - j < span.

    True means "position t may read memory row j".
    """
    t = torch.arange(seq_len).unsqueeze(1)
    j = torch.arange(seq_len).unsqueeze(0)
    return (j <= t) & ((t - j) < span)


def region1_rows(token_embeddings: torch.Tensor) -> torch.Tensor:
    """Region 1 memory rows are the token embeddings, position NOT added to rows.

    Position enters only through the relative-distance key embedding, so the
    same row means different things at different distances (spec 02, section 2).
    """
    return token_embeddings


def next_region_rows(prev_summary: torch.Tensor, prev_rows: torch.Tensor,
                     proj: nn.Module | None, ln: nn.Module) -> torch.Tensor:
    """m^r_j = LayerNorm(Proj(h^{r-1}_j) + m^{r-1}_j)   (spec 02, section 2).

    proj may be None to ablate the chaining path (memory test 4); then only
    the residual path survives, inside the LayerNorm.
    """
    if proj is None:
        return ln(prev_rows)
    return ln(proj(prev_summary) + prev_rows)


def relative_key_embedding(max_span: int, d_q: int, table: nn.Embedding | None = None):
    """Learned embedding over distances 0 .. max_span-1, added to keys.

    If `table` is given it is used directly (the model's owned embedding);
    otherwise a fresh uninitialized one is returned for tests/inspection.
    Distance semantics: distance 0 = the position t itself, increasing
    backwards in time.
    """
    if table is None:
        table = nn.Embedding(max_span, d_q)
    return table


def gather_windows(rows: torch.Tensor, span: int, window_offsets: torch.Tensor | None = None,
                   plain: bool | None = None):
    """Sliding window gather [B, T, d] -> key/value rows per position.

    Returns (windowed_rows [B, T, span, d], valid_mask [*, span]) where
    windowed_rows[..., t, i] is the row of position t + i - span + 1
    (i.e. i = span-1 is position t itself, i = 0 is the furthest past).
    Rows before the sequence start are duplicated from row 0 but flagged
    invalid in valid_mask (masked, not zero-filled — spec 02 section 1).

    `plain`: is `window_offsets` the default sliding window? Callers that
    know the answer from the CONFIG must pass it as a Python bool. The
    eager fallback compares tensors, which is a DATA-DEPENDENT branch:
    torch.compile cannot guard on it (`Could not guard on data-dependent
    expression Eq(u0, 1)`) and the whole forward stops being one graph,
    which is why the dot model got 0% from compile while the transformer
    got 25%. This is not a graph-break warning, it is a hard failure.
    """
    b, t, d = rows.shape
    device = rows.device
    if window_offsets is None:
        window_offsets = torch.arange(span, device=device) - span + 1  # [-(span-1) .. 0]
    window_offsets = window_offsets.to(device)
    tgt = torch.arange(span, device=device) - span + 1
    # Fast path (the default and by far the most common window): offsets are
    # exactly -(span-1)..0, i.e. a plain sliding window. Replicate-pad on the
    # left (out-of-range rows fall back to row 0, matching clamp_min(0)) and
    # use a stride view. This replaces a [B,T,span,d] fancy-index gather plus
    # its backward scatter with a view — measured as aten::_index_put_impl_
    # + aten::index in the step profile.
    if plain is None:
        plain = (window_offsets.numel() == tgt.numel()
                 and bool((window_offsets == tgt).all()))
    if plain:
        padded = F.pad(rows.transpose(1, 2), (span - 1, 0), mode="replicate")
        padded = padded.transpose(1, 2)                            # [B, T+span-1, d]
        windowed = padded.unfold(1, span, 1).transpose(-1, -2)      # [B, T, span, d]
        t_idx = torch.arange(t, device=device).unsqueeze(1)
        valid = t_idx + tgt.unsqueeze(0) >= 0
        return windowed, valid
    idx = torch.arange(t, device=device).unsqueeze(1) + window_offsets.unsqueeze(0)
    valid = idx >= 0
    idx = idx.clamp_min(0)
    windowed = rows[:, idx]          # fancy indexing: [B, T, span, d]
    return windowed, valid


def _window_read_reference(k_rows: torch.Tensor, v_rows: torch.Tensor,
                           q: torch.Tensor, rel_weight: torch.Tensor,
                           span: int) -> torch.Tensor:
    """Fused reference read from compact rows (no window materialization).

    k_rows [B,T,N,d_q] or [B,T,d_q]; v_rows [B,T,N,d_v] or [B,T,d_v];
    q [N,d_q]; rel_weight [span,d_q] (distance index). Returns [B,T,N,d_v].

    Relative embeddings enter as a per-slot score bias instead of being added
    to every windowed key. Only the small [B,T,N,span] attention tensor is
    materialized; values are contracted by looping over the `span` slots over
    a left-replicated padded row stream.
    """
    if k_rows.dim() not in (3, 4):
        raise ValueError(f"k_rows must be [B,T,d_q] or [B,T,N,d_q], got {tuple(k_rows.shape)}")
    if v_rows.dim() not in (3, 4):
        raise ValueError(f"v_rows must be [B,T,d_v] or [B,T,N,d_v], got {tuple(v_rows.shape)}")
    if q.dim() != 2:
        raise ValueError(f"q must be [N,d_q], got {tuple(q.shape)}")
    if span < 1:
        raise ValueError(f"span must be >= 1, got {span}")
    b, t = k_rows.shape[0], k_rows.shape[1]
    n, d_q = q.shape
    if v_rows.shape[0] != b or v_rows.shape[1] != t:
        raise ValueError("k_rows and v_rows must share [B,T]")
    if rel_weight.shape != (span, d_q):
        raise ValueError(
            f"rel_weight must be [{span},{d_q}], got {tuple(rel_weight.shape)}")
    if k_rows.dim() == 4 and k_rows.shape[2] != n:
        raise ValueError("per-dot k_rows must have N matching q")
    if v_rows.dim() == 4 and v_rows.shape[2] != n:
        raise ValueError("per-dot v_rows must have N matching q")

    device = k_rows.device
    dtype = k_rows.dtype
    # [B,T,N] raw key/query dot products (shared or per-dot keys).
    if k_rows.dim() == 4:
        raw_scores = torch.einsum("btnj,nj->btn", k_rows, q)
    else:
        raw_scores = torch.einsum("btj,nj->btn", k_rows, q)
    scores_win, valid = gather_windows(raw_scores, span, None, True)
    scores_win = scores_win.permute(0, 1, 3, 2)                # [B,T,N,w]
    # Slot i reads distance span-1-i, so rel_weight is used in reverse.
    rel_slots = rel_weight.flip(0)                             # [w,d_q]
    rel_bias = torch.einsum("nj,sj->ns", q.to(dtype), rel_slots.to(dtype))
    scores = (scores_win + rel_bias[None, None, :, :]) / math.sqrt(d_q)
    scores = scores.masked_fill(
        ~valid.to(device)[None, :, None, :], float("-inf"))
    attn = torch.nan_to_num(F.softmax(scores, dim=-1), nan=0.0)

    # Replicate-left pad values once; slot i is then the view [:, i:i+T].
    if v_rows.dim() == 4:
        pad = v_rows[:, :1].expand(-1, span - 1, -1, -1)
        v_pad = torch.cat([pad, v_rows], dim=1)                # [B,T+w-1,N,dv]
    else:
        pad = v_rows[:, :1].expand(-1, span - 1, -1)
        v_pad = torch.cat([pad, v_rows], dim=1)                # [B,T+w-1,dv]
    ctx = None
    for i in range(span):
        ai = attn[:, :, :, i].unsqueeze(-1)                    # [B,T,N,1]
        vi = v_pad[:, i:i + t]
        if vi.dim() == 3:
            vi = vi.unsqueeze(2)                               # [B,T,1,dv]
        term = ai * vi
        ctx = term if ctx is None else ctx + term
    assert ctx is not None
    return ctx


_VALIDATED_RUST_LIBS: set[str] = set()


def _validated_rust_library():
    from models import memory_rust

    lib = memory_rust.load_rust_library()
    path = str(getattr(lib, "_name", id(lib)))
    if path not in _VALIDATED_RUST_LIBS:
        # One-time load-time parity check against the canonical reference so
        # an explicit rust request cannot silently train with a bad kernel.
        g = torch.Generator().manual_seed(20261218)
        k = torch.randn(2, 5, 2, 3, generator=g)
        v = torch.randn(2, 5, 2, 4, generator=g)
        q = torch.randn(2, 3, generator=g)
        rel = torch.randn(4, 3, generator=g)
        with torch.no_grad():
            want = _window_read_reference(k, v, q, rel, 4)
            got, _ = memory_rust.rust_forward_raw(k, v, q, rel, 4, lib=lib)
        if not torch.allclose(want, got, atol=1e-4, rtol=1e-4):
            diff = (want - got).abs().max().item()
            raise memory_rust.MemoryRustError(
                f"Rust memory kernel parity mismatch (max abs diff {diff:.3g})")
        _VALIDATED_RUST_LIBS.add(path)
    return lib


def window_read(k_rows: torch.Tensor, v_rows: torch.Tensor,
                q: torch.Tensor, rel_weight: torch.Tensor,
                span: int, backend: str = "python") -> torch.Tensor:
    """One fixed-window read from compact rows: [B,T,N,d_v].

    backend: "python" (canonical fused reference), "rust" (CPU fp32 kernel;
    loud failure if unavailable/mismatched), or "auto" (Rust when available,
    else Python with a one-line warning).
    """
    mode = (backend or "python").strip().lower()
    if mode not in ("python", "rust", "auto"):
        raise ValueError(
            f"unknown window_read backend {backend!r}; expected python, rust or auto")
    can_rust = (
        k_rows.device.type == "cpu"
        and v_rows.device.type == "cpu"
        and q.device.type == "cpu"
        and rel_weight.device.type == "cpu"
        and k_rows.dtype == torch.float32
        and v_rows.dtype == torch.float32
        and q.dtype == torch.float32
        and rel_weight.dtype == torch.float32
    )
    if mode == "python" or not can_rust:
        if mode == "rust" and not can_rust:
            raise ValueError(
                "Rust window_read supports CPU float32 tensors only")
        return _window_read_reference(k_rows, v_rows, q, rel_weight, span)
    from models import memory_rust
    if mode == "auto":
        try:
            lib = _validated_rust_library()
        except memory_rust.MemoryRustError:
            return _window_read_reference(k_rows, v_rows, q, rel_weight, span)
    else:
        lib = _validated_rust_library()
    return memory_rust.window_read_rust(
        k_rows, v_rows, q, rel_weight, span, lib=lib)
