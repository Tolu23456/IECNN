"""Flags that would otherwise be silent no-ops must raise at build time."""
import pytest

torch = pytest.importorskip("torch")


def _build(**kw):
    from models.iecnn import build_iecnn
    from scripts.arm_specs import iecnn
    base = dict(seq_len=32, n_passes=1, n_dots=3, d_s=32, d=64, d_q=8,
                d_v=8, spans=(8,), read_ln=True, head_ln=True,
                per_dot_logits=False)
    base.update(kw)
    cfg = iecnn(**base)
    return build_iecnn(cfg, 256)


def test_read_ln_with_prob_head_raises():
    # _forward_prob builds the read from raw rows and has no hidden head.
    with pytest.raises(ValueError, match="head_mode='hidden'"):
        _build(head_mode="prob")


@pytest.mark.parametrize("key,value", [
    ("suffix_copy", 4),
    ("global_read", True),
    ("use_messages", True),
    ("dynamic_query", True),
])
def test_removed_mechanisms_fail_loudly(key, value):
    from models.iecnn import build_iecnn
    from scripts.arm_specs import iecnn
    cfg = iecnn(seq_len=32, n_passes=1, n_dots=3, d_s=32, d=64, d_q=8,
                d_v=8, spans=(8,), per_dot_logits=False)
    cfg["model"][key] = value
    with pytest.raises(ValueError, match="removed IECNN mechanisms"):
        build_iecnn(cfg, 256)


def test_cached_attention_with_unshared_pass_params_raises():
    with pytest.raises(ValueError, match="share_pass_params"):
        _build(n_passes=2, share_pass_params=False)


def test_post_glu_without_head_post_raises():
    with pytest.raises(ValueError, match="post_glu=True requires head_post > 0"):
        _build(head_post=0, post_glu=True)


def test_legal_combinations_still_build():
    _build()                                  # read_ln + head_ln + hidden
    _build(n_passes=2, share_pass_params=True)
    _build(head_mode="prob", read_ln=False, head_ln=False)
    _build(head_post=31, post_glu=True)        # SwiGLU post block
    _build(n_passes=2, share_pass_params=False, cache_attention=False)
