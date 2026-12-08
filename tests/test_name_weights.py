"""Pure-Python tests for the name-start loss marker."""

from scripts.name_weights import mark_name_weights


def test_marks_offsets_of_every_occurrence():
    text = "Zephyr ran. Zephyr sat. Zephyr!"
    w = mark_name_weights(text, ["Zephyr"], weight=9, offsets=(0, 1))
    pos = [i for i, v in enumerate(w) if v == 9]
    # the FIRST occurrence is the introduction, not a copy target; repeats are
    # at 12 and 24, and offset 1 is the following 'e'
    assert pos == [12, 13, 24, 25]


def test_whole_word_only():
    text = "Anna met Ann. Ann waved at Anna."
    w = mark_name_weights(text, ["Ann"], weight=7, offsets=(0,))
    tb = text.encode()
    starts = [i for i, v in enumerate(w) if v == 7]
    # "Anna" is not a whole-word match; the first "Ann" is the introduction
    assert starts == [len("Anna met Ann. ".encode())]


def test_utf8_prefix_byte_offsets():
    text = "é Zephyr. é Zephyr"
    w = mark_name_weights(text, ["Zephyr"], weight=5, offsets=(0,))
    assert len(w) == len(text.encode())
    second = len("é Zephyr. é ".encode())
    assert w[second] == 5 and w[second - 1] == 1


def test_offsets_beyond_name_are_ignored():
    text = "Bo ran. Bo ran."
    w = mark_name_weights(text, ["Bo"], weight=4, offsets=(0, 1, 2))
    s2 = len("Bo ran. ".encode())
    assert [i for i, v in enumerate(w) if v == 4] == [s2, s2 + 1]


def test_no_match_leaves_ones():
    text = "a plain sentence with no names"
    assert set(mark_name_weights(text, ["Zephyr"])) == {1}


def test_loss_weights_are_gathered_at_the_predicted_byte():
    """y[j] is train[i+1+j]; a weight gathered at i+j would hit the byte
    BEFORE every name start, which is the off-by-one this pins."""
    from scripts.name_weights import weight_index

    starts, t = [0, 7], 4
    idx = weight_index(starts, t)
    assert idx == [[1, 2, 3, 4], [8, 9, 10, 11]]
    # and the marked bytes are the name starts, not their predecessors
    text = "abc Zephyr Zephyr"
    w = mark_name_weights(text, ["Zephyr"], weight=9, offsets=(0,))
    for row in idx:
        assert [text[j] for j in row if w[j] == 9] in ([], ["Z"])
