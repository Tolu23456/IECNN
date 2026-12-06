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
    assert len(got) == len(banned)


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
    for name in list(info["used"])[:20]:
        assert raw.count(name.encode()) >= 2


def test_diverse_corpus_adds_name_initial_openings(tmp_path) -> None:
    out = tmp_path / "copy_open.bin"
    info = build_corpus_novel(str(out), 40, 0, "unused", seed=3, diverse=True)
    assert info["openings"] > 0
    raw = out.read_bytes().decode("utf-8", "replace")
    # every opening paragraph starts with one of the story's own names
    starts = [s.strip().split(" ")[0] for s in raw.split("<|endoftext|>")]
    assert sum(s and s[0].isupper() for s in starts) >= 30
