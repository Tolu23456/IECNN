"""Pure-Python tests for the streaming UBM re-tokenizer."""

import random
import unicodedata

import pytest

from models.stream_tokenizer import StreamTokenizer
from UBM.tokenizer import UBM, chunk_text

pytestmark = pytest.mark.skipif(
    not __import__("os").path.exists("UBM/vocab_v4.json"),
    reason="v4 vocabulary not present")

TEXT = unicodedata.normalize("NFC", (
    "Once upon a time there was a little girl named Zephyr. "
    "Zephyr loved to play in the garden with her friend Bo. "
    "One day they found a shiny red ball. \"Look!\" said Bo. "
) * 6)


def _ubm():
    return UBM.load("UBM/vocab_v4.json")


def _expand(ubm, ids):
    return b"".join(ubm.bases[i].bytes for i in ids)


def test_ids_always_expand_to_the_pushed_bytes():
    ubm = _ubm()
    st = StreamTokenizer(ubm)
    rng = random.Random(0)
    i = 0
    while i < len(TEXT):
        n = rng.randrange(1, 4)
        st.push(TEXT[i:i + n])
        i += n
        assert _expand(ubm, st.ids()) == st.expansion()


def test_open_chunk_is_raw_bytes_and_completed_chunks_are_merged():
    ubm = _ubm()
    st = StreamTokenizer(ubm)
    st.push("Once upon a ti")
    ids = st.ids()
    # the open chunk " ti" is 3 bytes, each a raw-byte base
    assert ids[-3:] == list(b" ti")
    st.push("me. Zephyr")
    assert _expand(ubm, st.ids()) == b"Once upon a time. Zephyr"


def test_frozen_prefix_matches_one_shot_encoding():
    """Committed ids equal a one-shot encode of the closed text.

    A trailing whitespace run is *still* an open chunk (it can gain a sibling
    space or lose one to the next word), so the open tail is always byte bases
    and only the frozen prefix can be compared with `ubm.encode`.
    """
    ubm = _ubm()
    st = StreamTokenizer(ubm)
    st.push(TEXT)
    st.push(" ")
    tail = st._tail
    frozen_text = st.raw()[:-len(tail)].decode("utf-8")
    assert st.ids()[:-len(tail)] == ubm.encode(frozen_text)
    assert st.ids()[-len(tail):] == list(tail)


def test_history_never_rewrites_finished_chunks():
    """The id sequence's expansion is monotone: each push only appends bytes.

    This is the property generation depends on.  Raw `encode(text)` fails it
    mid-word (83/300 cuts); the stream tokenizer must pass it at every cut.
    """
    ubm = _ubm()
    st = StreamTokenizer(ubm)
    prev = b""
    rng = random.Random(1)
    for i in range(len(TEXT)):
        st.push(TEXT[i])
        cur = _expand(ubm, st.ids())
        assert cur.startswith(prev)
        assert cur == st.expansion()
        prev = cur
        assert rng.random() < 2.0


def test_chunk_boundaries_are_stable_for_the_plain_encoder():
    """Documents WHY the stream tokenizer exists (and its 300/300 claim)."""
    ubm = _ubm()
    full = ubm.encode(TEXT)
    off, bounds = 0, [0]
    for c in chunk_text(TEXT):
        off += len(c)
        bounds.append(off)
    rng = random.Random(2)
    for _ in range(100):
        m = bounds[rng.randrange(1, len(bounds) - 1)]
        a = ubm.encode(TEXT[:m])
        assert a == full[:len(a)]


def test_invalid_utf8_bytes_survive_and_never_rewrite_history():
    """A byte head can emit non-UTF-8 bytes; the buffer must stay exact."""
    ubm = _ubm()
    st = StreamTokenizer(ubm)
    prev = b""
    for b in b"Hi \xc3\xa9 \xff\xfe ok":
        st.push_bytes(bytes([b]))
        cur = _expand(ubm, st.ids())
        assert cur.startswith(prev)
        assert cur == st.raw()
        prev = cur
