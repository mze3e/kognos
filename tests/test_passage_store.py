from array import array

import pytest

from kognos.passage_store import PassageStore, passage_key
from kognos.ranking import score_passages

A = ("one", "alpha", array("f", [1, 0]).tobytes())
B = ("two", "beta", array("f", [0, 1]).tobytes())
C = ("three", "gamma", None)


def test_snapshot_round_trip_and_subset(tmp_path):
    path = tmp_path / "generation ?1.sqlite"
    store = PassageStore(path, "example", 2)
    assert store.build(iter([A, B, A, C])) == 4
    subset = [C, A, C, A]
    keys = [passage_key(*row) for row in subset]
    reopened = PassageStore(path, "example", 2)
    assert reopened.score("gamma", [1, 0], keys) == score_passages("gamma", [1, 0], subset)
    with pytest.raises(FileExistsError):
        reopened.build([B])
    with pytest.raises(ValueError, match="Incompatible"):
        PassageStore(path, "other", 2).score("gamma", [1, 0], keys)
    with pytest.raises(ValueError, match="Rebuild"):
        reopened.score("gamma", [1, 0], [passage_key("changed", *A[1:])])
    assert reopened.score("alpha", [1, 0], [passage_key(*A)]) == [1.0]


@pytest.mark.parametrize("rows", [[], [A, ("wrong", "size", b"x")],
                                 [B, ("broken", "vector", array("f", [float("nan"), 1]).tobytes())]])
def test_partial_build_is_not_published(tmp_path, rows):
    path = tmp_path / "store.sqlite"
    with pytest.raises(ValueError):
        PassageStore(path, "example", 2).build(rows)
    assert not path.exists()


def test_bounded_reads_preserve_order_across_batches(tmp_path, monkeypatch):
    import sqlite3

    store = PassageStore(tmp_path / "many.sqlite", "example", 2)
    corpus = [(str(n), "alpha", A[2] if n % 2 else B[2]) for n in range(300)]
    store.build(corpus)
    rows = corpus[::-1] + corpus + [C, C]
    keys = [passage_key(*row) for row in rows]
    original = sqlite3.connect
    statements = []

    def traced(*args, **kwargs):
        connection = original(*args, **kwargs)
        connection.set_trace_callback(statements.append)
        return connection

    monkeypatch.setattr(sqlite3, "connect", traced)
    assert store.score("alpha", [1, 0], iter(keys[:-2])) == score_passages("alpha", [1, 0], rows[:-2])
    assert sum("FROM passage WHERE" in sql for sql in statements) == 3
    with pytest.raises(ValueError, match="Rebuild"):
        store.score("alpha", [1, 0], iter(keys))
    assert store.score("alpha", [1, 0], []) == []
