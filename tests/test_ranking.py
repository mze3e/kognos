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
