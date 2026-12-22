"""Regression checks for selected Step 5 verification findings."""
import pytest

from kognos.models import NoteFrontMatter, SectionOverride
from kognos.signals import emit_signal
from kognos.vault import parse_sections, read_end_records
from kognos.writeback import decide, validate_tier


def test_human_approval_id_is_not_a_grant():
    gate = lambda **kwargs: {"outcome": "HUMAN_APPROVAL", "approval_id": "pending", "decision_id": "d", "evidence_id": "e"}
    with pytest.raises(PermissionError):
        decide(gate, action="propose", caller=None, resource="x", tier="working", payload={})


def test_reserved_events_rejected():
    with pytest.raises(ValueError):
        emit_signal(None, None, "playbook_workflow", {}, "x", ["x"])


def test_preamble_override_is_enforced():
    fm = NoteFrontMatter(classification="public", sections=[SectionOverride(anchor="__preamble__", classification="restricted")])
    assert parse_sections("private text", fm)[0].classification == "restricted"


def test_independent_verifier_is_normalized():
    with pytest.raises(ValueError):
        validate_tier("relationship", {"verifier": "author "}, "author")


def test_invalid_ledger_date_is_rejected(tmp_path):
    ledger = tmp_path / ".kognos" / "end-records"
    ledger.mkdir(parents=True)
    (ledger / "bad.md").write_text('{"note_id":"n","valid_to":"bad","recorded_until":"2024-01-01"}')
    with pytest.raises(ValueError):
        read_end_records(tmp_path)


def test_verified_approval_binds_exact_payload():
    class Gate:
        def __call__(self, **kwargs):
            return {"outcome": "HUMAN_APPROVAL", "approval_id": "a", "decision_id": "d", "evidence_id": "e"}

        def verify_approval(self, *, approval_id, action, resource, content_hash):
            return {"approval_id": approval_id, "approval_status": "approved", "approved_content_hash": content_hash}

    assert decide(Gate(), action="propose", caller=None, resource="x", tier="working", payload={"text": "😀"})["approval_id"] == "a"
    class Pending(Gate):
        def verify_approval(self, **kwargs):
            return {"approval_id": "a", "approval_status": "pending", "approved_content_hash": kwargs["content_hash"]}
    with pytest.raises(PermissionError):
        decide(Pending(), action="propose", caller=None, resource="x", tier="working", payload={})


def test_bad_ledger_does_not_clear_index_and_degrades_health(tmp_path):
    from kognos import SqliteIndex
    vault = tmp_path / "vault"
    vault.mkdir()
    (vault / "note.md").write_text('---\nclassification: public\ncollection: c\nzones: [z]\napproval_status: approved\n---\nbody')
    index = SqliteIndex(tmp_path / "index.db")
    index.sync_vault(vault)
    ledger = vault / ".kognos" / "end-records"
    ledger.mkdir(parents=True)
    (ledger / "bad.md").write_text("{")
    with pytest.raises(ValueError):
        index.rebuild_from_vault(vault)
    assert index.get_note("note") is not None
    assert index.stats()["status"] == "degraded"

@pytest.mark.parametrize('kind', ['sqlite', 'postgres', 'neo4j'])
def test_finding_4_closures_sync_history_and_removal(tmp_path, kind):
    from kognos.index import SqliteIndex
    from kognos.models import CatalogFilter
    from kognos.vault import write_end_record
    from test_step4 import FakePostgresConnection, FakeNeo4jDriver
    from kognos.adapters.postgres import PostgresAgeIndexBackend
    from kognos.adapters.neo4j import Neo4jIndexBackend
    root = tmp_path / 'vault'
    root.mkdir()
    (root / 'a.md').write_text('---\ncollection: c\nzones: [z]\nclassification: public\napproval_status: approved\nvalid_from: 2020-01-01\nrecorded_at: 2020-01-01\n---\n# A\nhello')
    index = {'sqlite': lambda: SqliteIndex(), 'postgres': lambda: PostgresAgeIndexBackend(connection=FakePostgresConnection()), 'neo4j': lambda: Neo4jIndexBackend(driver=FakeNeo4jDriver())}[kind]()
    index.sync_vault(root)
    event = {'note_id': 'a', 'valid_to': '2023-01-01', 'recorded_until': '2024-01-01'}
    ledger = write_end_record(root, event)
    index.sync_vault(root)
    assert index.get_end_record('a')['valid_to'] == event['valid_to']
    def visible(valid, recorded):
        return index.filter_catalog(CatalogFilter(as_of_valid=valid, as_of_recorded=recorded))
    assert visible('2023-01-01', '2023-12-31')
    assert visible('2022-12-31', '2024-01-01')
    assert not visible('2023-01-01', '2024-01-01')
    ledger.unlink()
    index.sync_vault(root)
    assert index.get_end_record('a') is None
    assert visible('2023-01-01', '2024-01-01')


def test_finding_19_postgres_connections_and_default_ceiling(tmp_path):
    from kognos.adapters.postgres import PostgresAgeIndexBackend
    from test_step4 import FakePostgresConnection, _graph_note
    conn = FakePostgresConnection()
    index = PostgresAgeIndexBackend(connection=conn)
    assert any(sql.startswith("LOAD 'age'") for sql, _ in conn.calls)
    assert any(sql.startswith('SET search_path') for sql, _ in conn.calls)
    index.index_note(_graph_note(tmp_path, 'a', 'related:: [[b]]'))
    index.index_note(_graph_note(tmp_path, 'b'))
    assert index.neighbours('a') == []
    index.get_sections('a')
    assert any('%s::text IS NULL' in sql for sql, _ in conn.calls)


def test_finding_19_neo4j_rebuild_changes_vault(tmp_path):
    from kognos.adapters.neo4j import Neo4jIndexBackend
    from test_step4 import FakeNeo4jDriver
    first, second = tmp_path / 'first', tmp_path / 'second'
    first.mkdir(); second.mkdir()
    index = Neo4jIndexBackend(driver=FakeNeo4jDriver())
    index.sync_vault(first)
    index.rebuild_from_vault(second)
    assert index.get_vault_root() == str(second.resolve())
    index.sync_vault(second)
