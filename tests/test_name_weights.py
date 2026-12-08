"""Pure-Python tests for the name-start loss marker."""

from scripts.name_weights import mark_name_weights


def test_marks_offsets_of_every_occurrence():
    text = "Zephyr ran. Zephyr sat. Zephyr!"
    w = mark_name_weights(text, ["Zephyr"], weight=9, offsets=(0, 1))
    pos = [i for i, v in enumerate(w) if v == 9]
    # starts at 0, 12 and 24; offset 1 is the following 'e'
    assert pos == [0, 1, 12, 13, 24, 25]


def test_whole_word_only():
    text = "Anna met Ann. Ann waved at Anna."
    w = mark_name_weights(text, ["Ann"], weight=7, offsets=(0,))
    tb = text.encode()
    starts = [i for i, v in enumerate(w) if v == 7]
    assert starts == [len("Anna met ".encode()),
                      len("Anna met Ann. ".encode())]


def test_utf8_prefix_byte_offsets():
    text = "é Zephyr"
    w = mark_name_weights(text, ["Zephyr"], weight=5, offsets=(0,))
    assert len(w) == len(text.encode())
    # 'é' is two bytes, space one: the name starts at byte 3
    assert w == bytes([1, 1, 1, 5]) + bytes([1] * len(b"ephyr"))


def test_offsets_beyond_name_are_ignored():
    text = "Bo ran."
    w = mark_name_weights(text, ["Bo"], weight=4, offsets=(0, 1, 2))
    assert [i for i, v in enumerate(w) if v == 4] == [0, 1]


def test_no_match_leaves_ones():
    text = "a plain sentence with no names"
    assert set(mark_name_weights(text, ["Zephyr"])) == {1}
