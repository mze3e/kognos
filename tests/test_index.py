import pytest
from kognos.index import check_fts5_available
from kognos.models import CatalogFilter
from kognos.vault import load_note


def test_fts_and_safe_special_characters(setup):
    _, index, _ = setup
    assert check_fts5_available()
    assert index.search_text('alpha')
    assert index.search_text('"alpha" OR (policy)')
    assert index.search_text('!!!') == []
    assert all(h.anchor != 'secret' for h in index.search_text('alpha', filters=CatalogFilter(max_classification='internal')))


def test_catalog_filters(setup):
    _, index, _ = setup
    assert len(index.filter_catalog(CatalogFilter(collections=['policies'], zones=['advisory'], max_classification='internal'))) == 2
    assert len(index.filter_catalog(CatalogFilter(allow_drafts=True))) == 3
    assert not index.filter_catalog(CatalogFilter(collections=['other']))
    assert not index.filter_catalog(CatalogFilter(zones=['other']))
    assert not index.filter_catalog(CatalogFilter(max_classification='public'))
    assert not index.filter_catalog(CatalogFilter(ontology_class='Policy', as_of_valid='2019-01-01'))
    assert not index.filter_catalog(CatalogFilter(ontology_class='Policy', as_of_recorded='2019-01-01'))


def test_graph_traversal(setup):
    _, index, _ = setup
    filters = CatalogFilter(max_classification="internal", allow_drafts=True)
    assert {n.note_id for n in index.neighbours('a', max_hops=1, filters=filters)} == {'b'}
    assert {n.note_id for n in index.neighbours('a', max_hops=3, filters=filters)} == {'b', 'c'}
    assert {n.note_id for n in index.neighbours('a', relation='related', filters=filters)} == {'b'}
    assert {n.note_id for n in index.neighbours('b', max_hops=1, direction='in', filters=filters)} == {'a'}
    with pytest.raises(ValueError):
        index.neighbours('a', direction='invalid')


def test_vectors_remove_and_rebuild(setup):
    vault, index, _ = setup
    index.index_note(load_note(vault / 'a.md', vault), [1, 0])
    assert index.search_vector([1, 0])[0].score == pytest.approx(1)
    assert not index.search_vector([0, 0])
    assert index.remove_note('a') and not index.remove_note('a')
    assert index.rebuild_from_vault(vault) == 3
    assert len(index.filter_catalog()) == 2


def test_hidden_documents_do_not_change_visible_relevance(setup):
    vault, index, _ = setup
    filters = CatalogFilter(collections=["policies"], zones=["advisory"], max_classification="internal")
    before = index.search_text("alpha", filters=filters)
    assert before
    (vault / "other.md").write_text(
        "---\ncollection: policies\nclassification: internal\nzones: [other]\napproval_status: approved\n---\n"
        + "alpha " * 1000
    )
    index.index_note(load_note(vault / "other.md", vault))
    assert index.search_text("alpha", filters=filters) == before


def test_scoped_search_preserves_outer_transaction(setup):
    _, index, _ = setup
    index.conn.execute("BEGIN")
    index.conn.execute("INSERT INTO metadata VALUES ('test-snapshot', 'open')")
    assert index.search_text("alpha")
    assert index.conn.in_transaction
    assert not index.conn.execute("SELECT 1 FROM sqlite_temp_master WHERE name LIKE 'scoped%'").fetchone()
    index.conn.rollback()
    assert not index.conn.execute("SELECT 1 FROM metadata WHERE key='test-snapshot'").fetchone()


def test_query_only_ranking(setup):
    _, index, _ = setup
    expected = index.search_text("alpha")
    index.conn.execute("PRAGMA query_only=ON")
    try:
        assert expected and index.search_text("alpha") == expected
    finally:
        index.conn.execute("PRAGMA query_only=OFF")


def test_interrupted_ranking_preserves_transaction(setup, monkeypatch):
    import sqlite3
    _, index, _ = setup
    index.conn.execute("CREATE TEMP TABLE marker(value)")
    index.conn.execute("INSERT INTO marker VALUES (42)")
    connect = sqlite3.connect

    def interrupt_insert(*args, **kwargs):
        scratch = connect(*args, **kwargs)
        def trace(statement):
            if statement.startswith("INSERT INTO temp.scoped"):
                scratch.set_progress_handler(lambda: 1, 1)
        scratch.set_trace_callback(trace)
        return scratch

    monkeypatch.setattr(sqlite3, "connect", interrupt_insert)
    with pytest.raises(sqlite3.OperationalError, match="interrupted"):
        index.search_text("alpha")
    assert index.conn.in_transaction
    assert index.conn.execute("SELECT value FROM marker").fetchone()[0] == 42
    index.conn.rollback()


def test_search_limit_cannot_overflow_sqlite(setup):
    _, index, _ = setup
    assert index.search_text("alpha", limit=2**63) == index.search_text("alpha")
