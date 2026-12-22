"""Fused window-read parity, causality, model wiring and Rust kernel tests."""
from __future__ import annotations

import math
import os
import shutil
import subprocess
from pathlib import Path

import pytest
import torch

from config import load_config
from models.iecnn import build_iecnn
from models.memory import gather_windows, window_read
from models.memory_rust import (
    MemoryRustUnavailable,
    _library_name,
    load_rust_library,
)

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "memory_rs" / "Cargo.toml"


def _old_gathered_read(k, v, q, rel_weight, span):
    """Reference implementation of the pre-fusion Gather + add-rel path."""
    b, t = k.shape[0], k.shape[1]
    n, d_q = q.shape

    def gather(rows):
        if rows.dim() == 4:
            nn, dd = rows.shape[2], rows.shape[3]
            flat = rows.reshape(b, t, nn * dd)
            w, _ = gather_windows(flat, span, None, True)
            return w.reshape(b, t, span, nn, dd)
        return gather_windows(rows, span, None, True)[0]

    offs = torch.arange(span) - span + 1
    dist = (-offs).clamp_min(0)
    rel = rel_weight[dist]                                  # [span,d_q]
    tk = gather(k)
    tv = gather(v)
    if k.dim() == 4:
        wind_k = tk + rel[None, None, :, None, :]
        scores = torch.einsum("btwnj,nj->btnw", wind_k, q)
    else:
        wind_k = tk + rel[None, None]
        scores = torch.einsum("btwj,nj->btnw", wind_k, q)
    scores = scores / math.sqrt(d_q)
    ti = torch.arange(t).unsqueeze(1)
    valid = ti + offs.unsqueeze(0) >= 0
    scores = scores.masked_fill(~valid[None, :, None, :], float("-inf"))
    attn = torch.nan_to_num(torch.softmax(scores, dim=-1), nan=0.0)
    if v.dim() == 4:
        return torch.einsum("btnw,btwnv->btnv", attn, tv)
    return torch.bmm(attn.reshape(b * t, n, span),
                     tv.reshape(b * t, span, v.shape[-1])).reshape(b, t, n, -1)


_CASES = [
    # b, t, n, span, d_q, d_v, per_dot_k, per_dot_v
    (2, 7, 3, 5, 8, 6, True, True),
    (1, 3, 2, 5, 4, 4, True, True),       # T < span
    (2, 5, 2, 5, 4, 3, True, True),       # T == span
    (1, 4, 1, 1, 3, 5, True, True),       # span == 1
    (2, 6, 3, 4, 5, 7, False, False),     # shared k/v
    (2, 6, 3, 4, 5, 7, True, False),      # mixed per-dot k, shared v
]


def _make_case(case, seed=101):
    b, t, n, span, dq, dv, pk, pv = case
    g = torch.Generator().manual_seed(seed)
    k = torch.randn((b, t, n, dq) if pk else (b, t, dq), generator=g,
                    requires_grad=True)
    v = torch.randn((b, t, n, dv) if pv else (b, t, dv), generator=g,
                    requires_grad=True)
    q = torch.randn(n, dq, generator=g, requires_grad=True)
    rel = torch.randn(span, dq, generator=g, requires_grad=True)
    return k, v, q, rel


@pytest.mark.parametrize("case", _CASES)
def test_fused_python_matches_gathered_reference_forward_and_backward(case):
    b, t, n, span, dq, dv, pk, pv = case
    k, v, q, rel = _make_case(case)
    out_new = window_read(k, v, q, rel, span, backend="python")
    out_old = _old_gathered_read(k, v, q, rel, span)
    assert out_new.shape == (b, t, n, dv)
    assert torch.allclose(out_new, out_old, atol=1e-5, rtol=1e-5), \
        (out_new - out_old).abs().max().item()
    g_out = torch.randn_like(out_new)
    grads_new = torch.autograd.grad(
        out_new, (k, v, q, rel), g_out, retain_graph=True)
    grads_old = torch.autograd.grad(out_old, (k, v, q, rel), g_out)
    for gn, go in zip(grads_new, grads_old):
        assert gn.shape == go.shape
        assert torch.allclose(gn, go, atol=1e-5, rtol=1e-4), \
            (gn - go).abs().max().item()


def test_fused_read_is_causal_for_future_rows():
    case = _CASES[0]
    b, t, n, span, dq, dv, pk, pv = case
    k, v, q, rel = _make_case(case, seed=202)
    with torch.no_grad():
        base = window_read(k.detach(), v.detach(), q.detach(), rel.detach(),
                           span, backend="python")
    k2, v2 = k.detach().clone(), v.detach().clone()
    k2[:, 4:] = torch.randn_like(k2[:, 4:])
    v2[:, 4:] = torch.randn_like(v2[:, 4:])
    with torch.no_grad():
        changed = window_read(k2, v2, q.detach(), rel.detach(), span,
                              backend="python")
    assert torch.allclose(base[:, :4], changed[:, :4], atol=1e-6, rtol=1e-6)
    assert not torch.allclose(base[:, 4:], changed[:, 4:])


def _small_model_cfg(*, fused: bool, backend: str = "python") -> dict:
    cfg = load_config(ROOT / "configs" / "base.yaml")
    cfg["model"].update({
        "kind": "iecnn", "d": 16, "d_q": 8, "d_v": 12, "d_s": 16,
        "n_dots": 3, "n_regions": 1, "n_passes": 2, "spans": [5],
        "share_pass_params": True, "use_weights": True,
        "pooling": "log_linear", "use_cross_region": False,
        "cell": "lug", "state_carry": True, "carry_chunk": 4,
        "head_mode": "prob", "per_dot_logits": True, "in_ln": True,
        "clean_mode": False, "independent_dots": True,
        "fast_dot_math": True, "fused_read": fused,
        "window_read_backend": backend,
    })
    return cfg


def test_fused_region_matches_gathered_region_forward_and_backward():
    torch.manual_seed(0)
    base = build_iecnn(_small_model_cfg(fused=False), 64)
    fused = build_iecnn(_small_model_cfg(fused=True, backend="python"), 64)
    fused.load_state_dict(base.state_dict())
    x = torch.randint(0, 64, (2, 9))
    loss_a = base(x)["final_log_probs"][0, :, 7].sum()
    loss_b = fused(x)["final_log_probs"][0, :, 7].sum()
    assert torch.allclose(loss_a, loss_b, atol=1e-5, rtol=1e-5), \
        (loss_a - loss_b).abs().item()
    loss_a.backward()
    loss_b.backward()
    ga = base.regions[0].rel_emb.weight.grad
    gb = fused.regions[0].rel_emb.weight.grad
    assert torch.allclose(ga, gb, atol=1e-5, rtol=1e-4), \
        (ga - gb).abs().max().item()
    gka = base.regions[0].w_k.grad
    gkb = fused.regions[0].w_k.grad
    assert torch.allclose(gka, gkb, atol=1e-5, rtol=1e-4)


def test_fused_read_rejects_incompatible_flags():
    cfg = _small_model_cfg(fused=True)
    cfg["model"]["read_mode"] = "secluded"
    with pytest.raises(ValueError, match="fused_read is incompatible"):
        build_iecnn(cfg, 64)


@pytest.fixture(scope="module")
def rust_lib_path() -> Path:
    cargo = shutil.which("cargo")
    if not cargo or not shutil.which("rustc"):
        pytest.skip("cargo/rustc unavailable; skipping Rust memory kernel tests")
    proc = subprocess.run(
        [cargo, "build", "--quiet", "--offline", "--manifest-path", str(MANIFEST)],
        capture_output=True, text=True)
    if proc.returncode != 0:
        pytest.fail(f"cargo build failed:\n{proc.stdout}\n{proc.stderr}")
    path = ROOT / "memory_rs" / "target" / "debug" / _library_name()
    if not path.is_file():
        pytest.fail(f"built memory_rs library not found: {path}")
    return path


@pytest.fixture
def rust_env(monkeypatch, rust_lib_path):
    monkeypatch.setenv("IECNN_MEMORY_RS_LIB", str(rust_lib_path))


@pytest.mark.parametrize("case", _CASES)
def test_rust_kernel_matches_python_reference_forward_and_backward(
        case, rust_env):
    k, v, q, rel = _make_case(case, seed=303)
    span = case[3]
    out_py = window_read(k, v, q, rel, span, backend="python")
    out_rs = window_read(k, v, q, rel, span, backend="rust")
    assert torch.allclose(out_rs, out_py, atol=1e-5, rtol=1e-5), \
        (out_rs - out_py).abs().max().item()
    g_out = torch.randn_like(out_py)
    grads_py = torch.autograd.grad(out_py, (k, v, q, rel), g_out, retain_graph=True)
    grads_rs = torch.autograd.grad(out_rs, (k, v, q, rel), g_out)
    for gp, gr in zip(grads_py, grads_rs):
        assert torch.allclose(gr, gp, atol=1e-5, rtol=1e-4), \
            (gr - gp).abs().max().item()


def test_rust_backend_auto_and_missing_loud_failure(monkeypatch, rust_env):
    case = _CASES[0]
    k, v, q, rel = _make_case(case, seed=404)
    span = case[3]
    out_py = window_read(k, v, q, rel, span, backend="python")
    out_auto = window_read(k, v, q, rel, span, backend="auto")
    assert torch.allclose(out_auto, out_py, atol=1e-5, rtol=1e-5)
    monkeypatch.setenv("IECNN_MEMORY_RS_LIB", "/nonexistent/libmemory_rs.so")
    with pytest.raises(MemoryRustUnavailable):
        load_rust_library()
    with pytest.raises(MemoryRustUnavailable):
        window_read(k, v, q, rel, span, backend="rust")
    # auto falls back to the Python reference when Rust is unavailable.
    out_fallback = window_read(k, v, q, rel, span, backend="auto")
    assert torch.allclose(out_fallback, out_py, atol=1e-6, rtol=1e-6)
