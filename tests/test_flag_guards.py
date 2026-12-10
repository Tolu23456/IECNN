"""Flags that would otherwise be silent no-ops must raise at build time."""
import pytest

torch = pytest.importorskip("torch")


def _build(**kw):
    from models.iecnn import build_iecnn
    from scripts.arm_specs import iecnn
    base = dict(seq_len=32, n_passes=1, n_dots=3, d_s=32, d=64, d_q=8,
                d_v=8, spans=(8,), read_ln=True, head_ln=True,
                global_read=True, suffix_copy=0, per_dot_logits=False)
    # arm_specs pins these two; override in the built dict, not the signature.
    pin = {k: kw.pop(k) for k in ("share_pass_params", "cache_attention")
           if k in kw}
    base.update(kw)
    cfg = iecnn(**base)
    cfg["model"].update(pin)
    return build_iecnn(cfg, 256)


def test_read_ln_with_prob_head_raises():
    # _forward_prob builds the read from raw rows and has no hidden head.
    with pytest.raises(ValueError, match="head_mode='hidden'"):
        _build(head_mode="prob")


def test_suffix_copy_k8_raises_instead_of_overflowing_int64():
    with pytest.raises(ValueError, match="overflows the int64"):
        _build(suffix_copy=8)


def test_cached_attention_with_unshared_pass_params_raises():
    with pytest.raises(ValueError, match="share_pass_params"):
        _build(n_passes=2, share_pass_params=False)


def test_legal_combinations_still_build():
    _build()                                  # read_ln + head_ln + hidden
    _build(suffix_copy=4)                     # k within int64
    _build(n_passes=2, share_pass_params=True)
    _build(head_mode="prob", read_ln=False, head_ln=False)
    _build(n_passes=2, share_pass_params=False, cache_attention=False)
