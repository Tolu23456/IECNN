"""ctypes binding for the std-only Rust fused window-read kernel (CPU fp32).

The Python reference in ``models/memory.py`` remains canonical. This module
only wraps the C ABI exported by ``memory_rs/``; callers normally go through
``models.memory.window_read`` for backend selection and fallback/parity.
"""
from __future__ import annotations

import ctypes
import os
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]


class MemoryRustError(RuntimeError):
    """Base error for the Rust memory kernel."""


class MemoryRustUnavailable(MemoryRustError):
    """The Rust memory library cannot be found or loaded."""


def _library_name() -> str:
    if os.name == "nt":
        return "memory_rs.dll"
    if os.uname().sysname == "Darwin":
        return "libmemory_rs.dylib"
    return "libmemory_rs.so"


def find_rust_library(repo_root=None) -> Path | None:
    """Locate the memory_rs cdylib, honoring IECNN_MEMORY_RS_LIB first."""
    override = os.environ.get("IECNN_MEMORY_RS_LIB")
    if override:
        path = Path(override)
        if not path.is_file():
            raise MemoryRustUnavailable(
                f"IECNN_MEMORY_RS_LIB does not exist: {path}")
        return path
    root = Path(repo_root) if repo_root is not None else REPO_ROOT
    name = _library_name()
    for profile in ("release", "debug"):
        candidate = root / "memory_rs" / "target" / profile / name
        if candidate.is_file():
            return candidate
    return None


_LIBS: dict[str, ctypes.CDLL] = {}


def _configure_library(lib: ctypes.CDLL) -> None:
    ptr = ctypes.c_void_p
    usize = ctypes.c_size_t
    c_int = ctypes.c_int
    lib.window_read_fwd.argtypes = [
        ptr, ptr, ptr, ptr, ptr, ptr,
        usize, usize, usize, usize, usize, usize,
        c_int, c_int,
    ]
    lib.window_read_fwd.restype = c_int
    lib.window_read_bwd.argtypes = [
        ptr, ptr, ptr, ptr, ptr, ptr,
        ptr, ptr, ptr, ptr,
        usize, usize, usize, usize, usize, usize,
        c_int, c_int,
    ]
    lib.window_read_bwd.restype = c_int


def load_rust_library(path=None):
    """Load and configure the cdylib; raises MemoryRustUnavailable loudly."""
    if path is None:
        path = find_rust_library()
        if path is None:
            raise MemoryRustUnavailable(
                "Rust memory kernel requested but no library was found; build "
                "it with `cargo build --release --manifest-path "
                "memory_rs/Cargo.toml --offline` or set IECNN_MEMORY_RS_LIB")
    path = Path(path)
    key = str(path.resolve())
    cached = _LIBS.get(key)
    if cached is not None:
        return cached
    try:
        lib = ctypes.CDLL(str(path))
    except OSError as exc:
        raise MemoryRustUnavailable(
            f"cannot load Rust memory library {path}: {exc}") from exc
    try:
        _configure_library(lib)
    except AttributeError as exc:
        raise MemoryRustUnavailable(
            f"Rust memory library {path} is missing window_read symbols: {exc}"
        ) from exc
    _LIBS[key] = lib
    return lib


def _check_shapes(k: torch.Tensor, v: torch.Tensor, q: torch.Tensor,
                  rel: torch.Tensor, span: int):
    if k.dim() not in (3, 4):
        raise ValueError(f"k must be [B,T,d_q] or [B,T,N,d_q], got {tuple(k.shape)}")
    if v.dim() not in (3, 4):
        raise ValueError(f"v must be [B,T,d_v] or [B,T,N,d_v], got {tuple(v.shape)}")
    if q.dim() != 2:
        raise ValueError(f"q must be [N,d_q], got {tuple(q.shape)}")
    b, t = k.shape[0], k.shape[1]
    n, d_q = q.shape
    dv = v.shape[-1]
    if span < 1:
        raise ValueError(f"span must be >= 1, got {span}")
    if v.shape[0] != b or v.shape[1] != t:
        raise ValueError("k and v must share [B,T]")
    if rel.shape != (span, d_q):
        raise ValueError(f"rel must be [{span},{d_q}], got {tuple(rel.shape)}")
    if k.dim() == 4 and k.shape[2] != n:
        raise ValueError("per-dot k must have N matching q")
    if v.dim() == 4 and v.shape[2] != n:
        raise ValueError("per-dot v must have N matching q")
    return b, t, n, span, d_q, dv, int(k.dim() == 4), int(v.dim() == 4)


def rust_forward_raw(k: torch.Tensor, v: torch.Tensor, q: torch.Tensor,
                     rel: torch.Tensor, span: int, lib=None):
    """Run the raw Rust forward; returns (ctx [B,T,N,dv], attn [B,T,N,w])."""
    for name, ten in (("k", k), ("v", v), ("q", q), ("rel", rel)):
        if ten.device.type != "cpu" or ten.dtype != torch.float32:
            raise ValueError(f"{name} must be CPU float32 for Rust window_read")
    k = k.contiguous()
    v = v.contiguous()
    q = q.contiguous()
    rel = rel.contiguous()
    b, t, n, span, d_q, d_v, pk, pv = _check_shapes(k, v, q, rel, span)
    if lib is None:
        lib = load_rust_library()
    ctx = torch.empty((b, t, n, d_v), dtype=torch.float32, device=k.device)
    attn = torch.empty((b, t, n, span), dtype=torch.float32, device=k.device)
    rc = lib.window_read_fwd(
        k.data_ptr(), v.data_ptr(), q.data_ptr(), rel.data_ptr(),
        ctx.data_ptr(), attn.data_ptr(),
        b, t, n, span, d_q, d_v, pk, pv)
    if rc != 0:
        raise MemoryRustError(f"window_read_fwd rejected arguments (rc={rc})")
    return ctx, attn


def rust_backward_raw(k: torch.Tensor, v: torch.Tensor, q: torch.Tensor,
                      rel: torch.Tensor, attn: torch.Tensor,
                      grad_ctx: torch.Tensor, span: int, lib=None):
    k = k.contiguous()
    v = v.contiguous()
    q = q.contiguous()
    rel = rel.contiguous()
    attn = attn.contiguous()
    grad_ctx = grad_ctx.contiguous()
    b, t, n, span, d_q, d_v, pk, pv = _check_shapes(k, v, q, rel, span)
    if lib is None:
        lib = load_rust_library()
    gk = torch.empty_like(k)
    gv = torch.empty_like(v)
    gq = torch.empty_like(q)
    grel = torch.empty_like(rel)
    rc = lib.window_read_bwd(
        k.data_ptr(), v.data_ptr(), q.data_ptr(), rel.data_ptr(),
        attn.data_ptr(), grad_ctx.data_ptr(),
        gk.data_ptr(), gv.data_ptr(), gq.data_ptr(), grel.data_ptr(),
        b, t, n, span, d_q, d_v, pk, pv)
    if rc != 0:
        raise MemoryRustError(f"window_read_bwd rejected arguments (rc={rc})")
    return gk, gv, gq, grel


class _WindowReadRust(torch.autograd.Function):
    @staticmethod
    def forward(ctx, k, v, q, rel, span, lib):
        out, attn = rust_forward_raw(k, v, q, rel, span, lib=lib)
        ctx.save_for_backward(k.contiguous(), v.contiguous(),
                              q.contiguous(), rel.contiguous(), attn)
        ctx.span = span
        ctx.lib = lib
        return out

    @staticmethod
    def backward(ctx, grad_out):
        k, v, q, rel, attn = ctx.saved_tensors
        gk, gv, gq, grel = rust_backward_raw(
            k, v, q, rel, attn, grad_out, ctx.span, lib=ctx.lib)
        return gk, gv, gq, grel, None, None


def window_read_rust(k: torch.Tensor, v: torch.Tensor, q: torch.Tensor,
                     rel: torch.Tensor, span: int, lib=None) -> torch.Tensor:
    """Autograd-aware Rust fused window read -> ctx [B,T,N,d_v]."""
    if lib is None:
        lib = load_rust_library()
    return _WindowReadRust.apply(k, v, q, rel, int(span), lib)
