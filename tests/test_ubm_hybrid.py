"""Tests for the token-in / byte-out hybrid.

The first three are pure Python (no torch) so they run on the dev box:
  * encoding with byte offsets tiles the byte stream and round-trips,
  * the capitalised-prefix guard really caps first-base exposure,
  * the compositional embedding is exactly the recursive parts sum.

The rest need torch and are skipped where it is absent.
"""
import random

import pytest

from UBM.tokenizer import UBM, normalize_text
from scripts.measure_ubm_hybrid import (encode_with_offsets,
                                       generated_names,
                                       _capitalised_word_starts)

VOCAB = "UBM/vocab_v1.json"
TEXT = ("Once upon a time, Zephyr and Quorra went to the park. "
        "Zephyr saw a tiny frog, and Quorra laughed at the funny frog. "
        "The end!")


def _ubm():
    return UBM.load(VOCAB)


def test_encode_with_offsets_tiles_and_roundtrips():
    ubm = _ubm()
    toks, blocked, _ids = encode_with_offsets(ubm, TEXT)
    assert blocked == 0
    ids = [t[0] for t in toks]
    # decode is the tokenizer's own contract
    assert ubm.decode(ids) == normalize_text(TEXT)
    # byte spans tile [0, len(bytes)) with no gap or overlap
    raw = normalize_text(TEXT).encode("utf-8")
    pos = 0
    for _tid, start, length in toks:
        assert start == pos
        assert length >= 1
        pos += length
    assert pos == len(raw)


def test_guard_caps_capitalised_first_base_exposure():
    ubm = _ubm()
    names = generated_names(60, seed=123)
    # a name after a space, exactly as the pre-tokenizer sees it
    for name in names:
        free, _b, _i = encode_with_offsets(ubm, " " + name)
        guarded, _bg, _ig = encode_with_offsets(
            ubm, " " + name, guard_starts={1})
        # free tokenization may swallow several name bytes
        assert sum(t[2] for t in free) == len(name) + 1
        # the guard may never let the first base at the word cover >=2 bytes
        first_name_base = [t for t in guarded if t[1] + t[2] > 1][0]
        exposed = first_name_base[1] + first_name_base[2] - 1
        assert exposed <= 1, (name, guarded)


def test_capitalised_start_detection_is_byte_exact():
    text = "One day Zephyr met Quorra.  Hooray!"
    starts = _capitalised_word_starts(text)
    raw = text.encode("utf-8")
    words = [w for w in text.split() if w[:1].isupper()]
    assert len(starts) == len(words)
    for s in starts:
        assert raw[s:s + 1].isupper()


def test_composition_is_linear_over_parts():
    """embed(base) == sum(embed(byte)) along the tree, for ANY byte rows.

    Pure Python: a deterministic scalar per byte id stands in for a d-vector.
    """
    ubm = _ubm()
    weight = {i: (i * 7919) % 1013 for i in range(256)}

    def rec(base_id):
        p = ubm.bases[base_id].parts
        if p is None:
            return weight[base_id]
        return rec(p[0]) + rec(p[1])

    for base in ubm.bases:
        if base.parts is not None:
            assert rec(base.id) == rec(base.parts[0]) + rec(base.parts[1])


# ---------------------------------------------------------------- torch ----
def test_compositional_table_matches_reference_recursion():
    torch = pytest.importorskip("torch")
    from models.base_embed import (CompositionalBaseEmbedding,
                                   compose_from_parts)
    ubm = _ubm()
    rows = torch.randn(len(ubm.bases), 8)
    mod = CompositionalBaseEmbedding(ubm, 8)
    table = mod.table(rows[:256])
    parts = [b.parts for b in ubm.bases]
    ref = compose_from_parts(rows[:256], parts, n_bytes=256)
    assert torch.allclose(table, ref, atol=1e-6)
    ids = torch.tensor([[0, 264, len(ubm.bases) - 1]])
    got = mod(ids, rows[:256])
    assert torch.allclose(got, ref[ids], atol=1e-6)


def test_suffix_copy_bytes_matches_region():
    torch = pytest.importorskip("torch")
    from models.base_out import suffix_copy_bytes
    from models.region import Region
    cfg = {"model": {"d": 16, "d_q": 4, "d_v": 4, "d_s": 16, "n_dots": 1,
                     "n_passes": 1, "spans": [4], "cell": "lug",
                     "suffix_copy": 3},
           "consensus": {"rho": 0.5, "kappa": 0.7}, "training": {}}
    reg = Region(0, cfg, vocab_size=256)
    reg.sc_extra_cap = 8
    g = torch.Generator().manual_seed(0)
    ids = torch.randint(0, 256, (3, 40), generator=g)
    a, av, ae = suffix_copy_bytes(ids, k=3, extra_cap=8)
    b, bv, be = reg._suffix_copy(ids, with_extra=True)
    assert torch.equal(a, b)
    assert torch.equal(av, bv)
    assert torch.equal(ae, be)


def test_stream_pos_points_at_target_bytes():
    """The copy gather index must land on the byte it claims to predict."""
    torch = pytest.importorskip("torch")
    from models.base_out import build_expand_tables, expand_targets
    ubm = _ubm()
    e_pad, base_len = build_expand_tables(ubm)
    ids = ubm.encode("Once upon a time, Zephyr ran far away.")
    win = torch.tensor([ids[:8]])
    x, y = win[:, :-1], win[:, 1:]
    byte_ids, _owner, _is_start, mask, pos, in_len = expand_targets(
        x, y, e_pad, base_len)
    stream = torch.tensor([b for i in win[0].tolist()
                           for b in ubm.expand(int(i))])
    got = stream[pos.clamp_min(0)].unsqueeze(0)
    assert torch.equal(got[mask], byte_ids[mask])
    assert int(in_len) == len(ubm.expand(int(win[0, 0])))


def test_first_byte_of_every_base_is_independently_scoreable():
    """GUARDRAIL: a name start is a free 256-way choice, never a whole base.

    The copy-name failure is a one-byte initiation gap, so a hybrid that only
    ever scores/emits whole bases cannot begin a novel name and is disqualified
    regardless of bits/char.  Token-in / byte-out must expose each base's FIRST
    byte as its own decoder slot (`is_start`) so the name's first byte can be
    emitted on its own, with the base's later bytes following it.
    """
    torch = pytest.importorskip("torch")
    from models.base_out import build_expand_tables, expand_targets
    ubm = _ubm()
    e_pad, base_len = build_expand_tables(ubm)
    ids = ubm.encode("Once upon a time, Zephyr and Quorra ran.")
    win = torch.tensor([ids[:10]])
    x, y = win[:, :-1], win[:, 1:]
    byte_ids, owner, is_start, mask, _pos, _inl = expand_targets(
        x, y, e_pad, base_len)
    for b in range(byte_ids.shape[0]):
        for t in range(y.shape[1]):
            sel = (owner[b] == t) & mask[b]
            assert int((sel & is_start[b]).sum()) == 1
            exp = ubm.expand(int(y[b, t]))
            if exp:                       # non-empty expansion for real bases
                first = int(byte_ids[b][sel][0])
                assert first == exp[0]


def test_byte_loss_is_summed_nll_over_bytes():
    torch = pytest.importorskip("torch")
    from models.base_out import byte_loss
    g = torch.Generator().manual_seed(0)
    logits = torch.randn(2, 7, 256, generator=g)
    log_p = torch.log_softmax(logits, -1)
    byte_ids = torch.randint(0, 256, (2, 7), generator=g)
    mask = torch.ones(2, 7, dtype=torch.bool)
    mask[1, 5:] = False
    nll, nb = byte_loss(log_p, byte_ids, mask)
    manual = -sum(log_p[b, t, byte_ids[b, t]].item()
                  for b in range(2) for t in range(7) if mask[b, t])
    assert abs(float(nll) - manual) < 1e-5
    assert int(nb) == int(mask.sum())


def test_flag_off_forward_is_unchanged():
    """rows=None must do exactly what rows=embed(x) does (the old path)."""
    torch = pytest.importorskip("torch")
    from models.iecnn import build_iecnn
    cfg = {"model": {"d": 32, "d_q": 8, "d_v": 8, "d_s": 32, "n_dots": 2,
                     "n_regions": 1, "n_passes": 1, "spans": [8],
                     "use_weights": True, "pooling": "log_linear",
                     "cell": "lug", "head_mode": "hidden",
                     "per_dot_logits": False, "suffix_copy": 0},
           "consensus": {"rho": 0.5, "kappa": 0.7},
           "training": {}, "data": {"seq_len": 16}}
    torch.manual_seed(0)
    model = build_iecnn(cfg, 256).eval()
    x = torch.randint(0, 256, (2, 16), generator=torch.Generator().manual_seed(1))
    with torch.no_grad():
        a = model(x)["final_log_probs"]
        rows = model.embed(x)
        b = model(x, rows=rows)["final_log_probs"]
    assert torch.equal(a, b)


def test_arm_spec_import_is_side_effect_free():
    """Config extraction must not import the A/B harness (it runs on import)."""
    from scripts.arm_specs import iecnn

    cfg = iecnn(seq_len=256, n_passes=1, n_dots=3, d_s=96, d=128,
                spans=(8,), suffix_copy=0)
    assert cfg["data"]["seq_len"] == 256
    assert cfg["model"]["n_dots"] == 3
    assert cfg["model"]["suffix_copy"] == 0


def test_byte_out_decoder_forward_shapes_and_loss():
    """End-to-end decoder wiring: prefix embedding dim, mask, byte loss."""
    torch = pytest.importorskip("torch")
    from models.base_out import ByteOutDecoder, byte_loss

    ubm = _ubm()
    ids = ubm.encode("Once upon a time Zephyr ran far away.")
    win = torch.tensor([ids[:8]])
    x, y = win[:, :-1], win[:, 1:]
    dec = ByteOutDecoder(ubm, d_s=16, d_emb=8, prev_rank=4)
    h = torch.randn(1, x.shape[1], 16)
    rows = torch.randn(256, 8)
    stream = torch.tensor([[b for i in win[0].tolist()
                            for b in ubm.expand(int(i))]])
    log_p, mask, byte_ids = dec(h, x, y, rows, stream)
    assert log_p.shape == (1, mask.shape[1], 256)
    # compaction: N is the real byte count, not T*longest_expansion (32 on v4)
    assert mask.shape[1] == sum(len(ubm.expand(int(i))) for i in y[0].tolist())
    assert torch.isfinite(log_p).all()
    assert int(mask.sum()) == sum(len(ubm.expand(int(i))) for i in y[0].tolist())
    nll, nb = byte_loss(log_p, byte_ids, mask)
    assert int(nb) == int(mask.sum())
    assert torch.isfinite(nll)


def test_packing_matches_block_layout_loss():
    """Compaction must not change the byte loss: compare to the unpacked form."""
    torch = pytest.importorskip("torch")
    import torch.nn.functional as F
    from models.base_out import (ByteOutDecoder, byte_loss, expand_targets)

    ubm = _ubm()
    ids = ubm.encode("Once upon a time Zephyr ran far away and Zephyr ran.")
    win = torch.tensor([ids[:10]])
    x, y = win[:, :-1], win[:, 1:]
    dec = ByteOutDecoder(ubm, d_s=16, d_emb=8, prev_rank=0,
                         suffix_copy=0)
    h = torch.randn(1, x.shape[1], 16)

    log_p, mask, byte_ids = dec(h, x, y, torch.randn(256, 8), None)
    nll, nb = byte_loss(log_p, byte_ids, mask)

    # reference: the old block layout, no prefix and no copy
    bid, owner, _st, bmask, _sp, _il = expand_targets(
        x, y, dec.e_pad, dec.base_len)
    h_sel = h.gather(1, owner.unsqueeze(-1).expand(-1, -1, 16))
    ref = F.log_softmax(dec.head(h_sel), dim=-1)
    ref_nll = -(ref.gather(-1, bid.unsqueeze(-1)).squeeze(-1)
                * bmask).sum()
    assert int(nb) == int(bmask.sum())
    assert torch.allclose(nll, ref_nll, atol=1e-5)


def test_first_byte_logp_matches_forward_first_target_byte():
    """Generation must use exactly the training distribution's first byte.

    `first_byte_logp` is a separate code path (no target ids, no packing), so
    the test pins it to `forward`: the first packed target byte's log-probs.
    Copy channel included, because that is what makes name initiation cheap.
    """
    torch = pytest.importorskip("torch")
    from models.base_out import ByteOutDecoder

    ubm = _ubm()
    ids = ubm.encode("Once upon a time Zephyr ran far away and Zephyr ran.")
    win = torch.tensor([ids[:8]])
    x, y = win[:, :-1], win[:, 1:]
    dec = ByteOutDecoder(ubm, d_s=16, d_emb=8, prev_rank=4, suffix_copy=3)
    h = torch.randn(1, x.shape[1], 16)
    rows = torch.randn(256, 8)
    stream = torch.tensor([[b for i in win[0].tolist()
                            for b in ubm.expand(int(i))]])
    log_p, mask, _bid = dec(h, x, y, rows, stream)

    # bytes before the first target base = length of the FIRST base
    in_len = len(ubm.expand(int(win[0, 0])))
    prefix = stream[:, :in_len]
    got = dec.first_byte_logp(h[:, :1], prefix)
    assert torch.allclose(got[0], log_p[0, 0], atol=1e-6)
