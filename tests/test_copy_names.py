"""Invariants for the copy-name fine-tune's synthetic data.

The held-out names are the measuring instrument for the whole experiment, so
they get a test instead of a comment:

  * names are pronounceable, capitalised, 4-8 letters and never a reserved
    stock name;
  * a name is never reused inside one corpus (copying cannot be replaced by
    recall of a name seen in another story);
  * the held-out generator can be told to avoid a training set, because the
    name space is finite and an independent RNG can still collide -- one
    collision would turn a copy score into a recall score.
"""
from __future__ import annotations

import random
import re

import pytest

# The module under test imports torch at module scope, so on a box without
# torch this file used to fail COLLECTION instead of skipping.  Everything here
# is a pure data invariant, but it can only be imported where torch exists.
pytest.importorskip("torch")

from scripts.finetune_ts_copyname import (H_REPEAT, RESERVED, build_corpus_novel,
                                          heldout_sets, make_name)
from scripts.probe_ts_quality import entities

VALID = re.compile(r"^[A-Z][a-z]{3,7}$")


def _names(sets: dict) -> set[str]:
    return {e for prompts in sets.values() for p in prompts for e in entities(p)}


def test_make_name_shape_and_reserved() -> None:
    rng = random.Random(4)
    for _ in range(500):
        n = make_name(rng)
        assert VALID.match(n), n
        assert n not in RESERVED


def test_heldout_sets_are_novel_and_cover_every_probe() -> None:
    sets = heldout_sets()
    assert set(sets) >= {"B_novel_names", "C_novel_frames", "D_distractors",
                         "E_gender", "F_multi_entity", "G_hard_names"}
    assert len(_names(sets)) >= 20


def test_heldout_honours_the_exclusion_set() -> None:
    banned = _names(heldout_sets())
    got = _names(heldout_sets(exclude=banned))
    assert not (got & banned)
    # The generator always finds replacements, so the name-bearing sets keep
    # their 24 names; only the fixed G/H prompts can be dropped, and only if a
    # corpus really contained one of those hard names.
    assert len(got) >= 20


def test_repeat_probe_target_is_in_its_prompt() -> None:
    assert H_REPEAT
    for prompt, target in H_REPEAT.items():
        assert target in prompt


def test_corpus_uses_each_name_once(tmp_path) -> None:
    out = tmp_path / "copy.bin"
    info = build_corpus_novel(str(out), 40, 0, "unused", seed=3)
    assert info["names"] == 120
    assert len(info["used"]) == 120
    raw = out.read_bytes()
    assert raw
    stories = raw.split(b"<|endoftext|>")
    # A chosen name can be UNUSED: five of the ten templates never mention
    # {c}, so a story may carry only two of its three names.  The invariants
    # that matter are (a) no name spans two stories -- otherwise copying could
    # be replaced by recall of a name seen elsewhere -- and (b) a name that is
    # present appears at least twice, because a single mention teaches nothing
    # and cannot be upweighted at its start (the marker skips the first).
    for name in info["used"]:
        pat = re.compile(rb"\b" + name.encode() + rb"\b")
        hits = [i for i, st in enumerate(stories) if pat.search(st)]
        assert len(hits) <= 1, (name, hits)
    used_any = 0
    for st in stories:
        for name in info["used"]:
            n = len(re.findall(rb"\b" + name.encode() + rb"\b", st))
            if n:
                used_any += 1
                assert n >= 2, (name, n, st[:80])
    assert used_any >= 80          # 40 stories, 2-3 names each


def test_diverse_corpus_adds_name_initial_openings(tmp_path) -> None:
    out = tmp_path / "copy_open.bin"
    info = build_corpus_novel(str(out), 40, 0, "unused", seed=3, diverse=True)
    assert info["openings"] >= 24            # ~80% of 40, deterministic seed
    raw = out.read_bytes().decode("utf-8", "replace")
    # every story starts a sentence with a capital, openings included
    starts = [s.strip().split(" ")[0] for s in raw.split("<|endoftext|>")]
    assert all(s and s[0].isupper() for s in starts if s)


def test_anagram_control_preserves_every_byte_but_order() -> None:
    """The order control must change order and nothing else.

    If the anagram lost a letter or changed the capitalisation shape, the
    same-vs-anagram comparison would measure byte frequency or case instead of
    sequence memory.
    """
    from collections import Counter

    from scripts.probe_copy_teacher import anagram

    for name in ("Zephyr", "Quucknou", "Xiomara", "Thaddeus", "Ngozi"):
        a = anagram(name)
        assert len(a) == len(name)
        assert Counter(a.lower()) == Counter(name.lower())
        assert a[0] != name[0]
        assert a[0].isupper() and a[1:].islower()


def test_recall_prompt_asks_after_introducing_the_name() -> None:
    """The recall probe is only valid if the question comes AFTER the name."""
    from scripts.probe_copy_prime import build_rows, prompt_for

    rows = build_rows(6, seed=5)
    names = {r["name"] for r in rows}
    assert len(names) == 6
    for r in rows:
        same = prompt_for(r, r["name"])
        assert same.count(r["name"]) == 2          # intro + second clause
        assert same.endswith('"My name is')
        other = prompt_for(r, r["other"])
        assert r["name"] not in other
        assert r["other"] in other


def test_copy_probe_labels_do_not_collide() -> None:
    """Two fine-tunes both save `best_copy.pt`; the report key must differ."""
    from scripts.probe_copy_prime import _label

    a = "/kaggle/input/notebooks/u/iecnn-ts-copyname/copy/best_copy.pt"
    b = "/kaggle/input/notebooks/u/iecnn-ts-copyname-open/copy/best_copy.pt"
    assert _label(a) != _label(b)
    assert _label(a).endswith("best_copy.pt")
    assert "iecnn-ts-copyname-open" in _label(b) or "iecnn-ts-copyname" != _label(b)


def test_name_weight_batch_credits_the_name_start_byte() -> None:
    """The gather must land on corpus byte `start`, not on the byte before it."""
    torch = pytest.importorskip("torch")
    from scripts.finetune_ts_copyname import T, name_weight_batch

    wts = torch.ones(3 + T + 2, dtype=torch.uint8)
    wts[11] = 10
    w = name_weight_batch(wts, [3], T, torch.device("cpu"), torch.float32)
    assert tuple(w.shape) == (1, T)
    # loss position j is scored against corpus byte start + 1 + j
    assert float(w[0, 7]) == 10.0          # 3 + 1 + 7 == 11
    assert float(w[0, 6]) == 1.0
    assert float(w[0].sum()) == 10.0 + (T - 1)


def test_cpu_weight_table_rejects_a_cuda_index() -> None:
    """Documents why the gather index is built on CPU, whatever the model's device.

    This is the error the 45-minute GPU name-weight run would have hit at step
    1: the table is a CPU tensor, and a CUDA index against it is illegal.
    """
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("needs CUDA to show the illegal placement")
    wts = torch.ones(8, dtype=torch.uint8)
    with pytest.raises(RuntimeError):
        wts[torch.tensor([1], device="cuda")]
