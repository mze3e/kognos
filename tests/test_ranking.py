from array import array
import pytest

from kognos.ranking import score_passages


def test_snapshot_scores_are_independent_of_other_passages():
    rows = [("NOTE", "account", array("f", [3, 4]).tobytes()),
            ("", "account", None), ("", "", array("f", [1]).tobytes())]
    scores = score_passages("account note", [3, 4], rows)
    assert scores == pytest.approx([1, .2, 0])
    assert score_passages("account note", [3, 4], rows[:1]) == scores[:1]
    assert score_passages("", [0, 0], rows) == [0, 0, 0]


def test_damaged_vectors_are_refused():
    for blob in (b"x", array("f", [float("nan")]).tobytes()):
        with pytest.raises(ValueError):
            score_passages("query", [1], [("", "", blob)])
    with pytest.raises(ValueError):
        score_passages("query", [float("inf")], [])


def test_opt_in_migration_quarantines_only_damaged_vectors():
    valid = ("good", "query", array("f", [1]).tobytes())
    rows = [valid, ("bad", "query", array("f", [float("nan")]).tobytes()), ("broken", "", b"x")]
    assert score_passages("query", [1], rows, damaged="lexical") == pytest.approx([1, .4, 0])
    with pytest.raises(ValueError):
        score_passages("query", [float("nan")], rows, damaged="lexical")


def test_compat_preserves_zero_and_damaged_positions():
    pytest.importorskip("numpy")
    rows = [("", "word", b"x"), ("", "word", array("f", [0, 0]).tobytes()),
            ("", "", array("f", [0, 1]).tobytes()), ("", "word", None)]
    assert score_passages("word", [0, 1], rows, numpy_compat=True,
                          damaged="lexical") == [.4, .4, .6, .4]
    assert score_passages("word", [0, 0], rows[1:], numpy_compat=True) == [.4, 0, .4]
