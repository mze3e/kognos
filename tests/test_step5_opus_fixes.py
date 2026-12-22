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


ALLOW = lambda **kw: {"outcome": "ALLOW", "decision_id": "d1", "evidence_id": "e1"}


def _caller(**kwargs):
    from kognos import CallerContext
    values = dict(caller_id="author", purpose="test", collections=["policies"], zones=["advisory"], max_classification="internal")
    values.update(kwargs)
    return CallerContext(**values)


def _vault(tmp_path, extra="", body="old content"):
    from kognos import SqliteIndex
    vault = tmp_path / "vault"
    vault.mkdir()
    (vault / "old.md").write_text(
        "---\ntitle: Old\ncollection: policies\nzones: [advisory]\nclassification: internal\n"
        f"approval_status: approved\nvalid_from: 2020-01-01\nrecorded_at: 2020-01-01\n{extra}---\n{body}\n"
    )
    index = SqliteIndex(tmp_path / "index.db")
    index.sync_vault(vault)
    return vault, index


def test_finding_1_emit_signal_cannot_publish_playbook(tmp_path):
    from kognos import FirmBrainService
    vault, index = _vault(tmp_path)
    service = FirmBrainService(index, gate=ALLOW)
    with pytest.raises(ValueError):
        service.emit_signal(_caller(), "playbook_workflow", {"key": "forged", "version": "1", "status": "published", "collection": "policies", "zones": ["advisory"]}, "policies", ["advisory"])
    with pytest.raises(ValueError):
        index.record_signal("playbook_workflow", {"key": "raw", "version": "1", "status": "published"})
    with pytest.raises(LookupError):
        service.get_playbook(_caller(), "forged")


def test_finding_2_replacement_keys_cannot_inject_front_matter(tmp_path):
    from kognos import FirmBrainService
    vault, index = _vault(tmp_path)
    service = FirmBrainService(index, gate=ALLOW)
    with pytest.raises(ValueError):
        service.append_end_record(_caller(), vault, "old", supersedes_payload={"note_id": "new", "body": "new", "x: 1\ncollection": "secrets"})
    assert not (vault / "new.md").exists()


def test_finding_3_supersede_keeps_section_scope_and_status(tmp_path):
    from dataclasses import replace
    from kognos import FirmBrainService, SqliteIndex
    from kognos.vault import load_note
    vault = tmp_path / "vault"
    vault.mkdir()
    (vault / "old.md").write_text(
        "---\ntitle: Old\ncollection: policies\nzones: [advisory]\nclassification: internal\n"
        "approval_status: draft\nvalid_from: 2020-01-01\nrecorded_at: 2020-01-01\n"
        "sections:\n  - anchor: secret\n    classification: restricted\n---\nRoot\n## Secret\nHidden\n"
    )
    index = SqliteIndex(tmp_path / "index.db")
    index.sync_vault(vault)
    service = FirmBrainService(index, gate=ALLOW)
    caller = replace(_caller(), max_classification="restricted", allow_drafts=True)
    service.append_end_record(caller, vault, "old", supersedes_payload={"note_id": "new", "body": "Root\n## Secret\nHidden\n"})
    replacement = load_note(vault / "new.md", vault)
    assert replacement.front_matter.approval_status == "draft"
    assert {section.anchor: section.classification for section in replacement.sections}["secret"] == "restricted"
    with pytest.raises(ValueError):
        service.append_end_record(caller, vault, "new", supersedes_payload={"note_id": "newer", "body": "x", "sections": []})


def test_finding_5_closure_signals_are_visible_and_do_not_hide_legacy(tmp_path):
    from kognos import FirmBrainService
    vault, index = _vault(tmp_path)
    service = FirmBrainService(index, gate=ALLOW)
    caller = _caller()
    service.emit_signal(caller, "ping", {"x": 1}, "policies", ["advisory"], occurred_at="2020-02-01")
    listed = service.list_signals_since(caller)
    kinds = {(item.get("event_type") or item.get("kind"), item.get("note_id")) for item in listed["signals"]}
    assert ("ping", None) in kinds or any(item.get("event_type") == "ping" for item in listed["signals"])
    assert any(item.get("kind") == "new" and item.get("note_id") == "old" for item in listed["signals"])
    service.append_end_record(caller, vault, "old", "2021-01-01", None, "done")
    ended = service.list_signals_since(caller, 0)
    assert any(item.get("event_type") == "ended" and item.get("collection") == "policies" for item in ended["signals"])


def test_finding_6_closures_preserve_history_and_planned_validity(tmp_path):
    from datetime import datetime, timedelta, timezone
    from kognos import CatalogFilter, FirmBrainService
    vault, index = _vault(tmp_path, extra="valid_to: 2027-01-01\n")
    service = FirmBrainService(index, gate=ALLOW)
    event = service.append_end_record(_caller(), vault, "old", "2026-06-01", None, "close planned")
    history = index.filter_catalog(CatalogFilter(as_of_valid="2021-01-01", as_of_recorded=event["recorded_until"]))
    assert any(row["note_id"] == "old" for row in history)
    future_root = tmp_path / "future"
    future_root.mkdir()
    vault2, index2 = _vault(future_root)
    future = (datetime.now(timezone.utc) + timedelta(days=30)).date().isoformat()
    FirmBrainService(index2, gate=ALLOW).append_end_record(_caller(), vault2, "old", future, None, "later")
    assert index2.filter_catalog(CatalogFilter())
    backdate_root = tmp_path / "backdate"
    backdate_root.mkdir()
    vault3, index3 = _vault(backdate_root)
    with pytest.raises(ValueError):
        FirmBrainService(index3, gate=ALLOW).append_end_record(_caller(), vault3, "old", "2021-01-01", "2020-01-01", "back")


def test_finding_7_invalid_ledger_fails_closed_on_sync(tmp_path):
    vault, index = _vault(tmp_path)
    (vault / "keep.md").write_text("---\nclassification: internal\ncollection: policies\nzones: [advisory]\napproval_status: approved\n---\nkeep\n")
    index.sync_vault(vault)
    (vault / "keep.md").unlink()
    ledger = vault / ".kognos" / "end-records"
    ledger.mkdir(parents=True)
    (ledger / "bad.md").write_text("{")
    with pytest.raises(ValueError):
        index.sync_vault(vault)
    assert index.get_note("keep") is not None
    assert index.stats()["status"] == "degraded"


def test_finding_8_apply_writeback_and_proposal_are_bound_and_durable(tmp_path):
    from kognos import FirmBrainService
    from kognos.vault import load_note
    vault, index = _vault(tmp_path)
    seen = {}
    def gate(**kwargs):
        seen.update(kwargs)
        return ALLOW(**kwargs)
    service = FirmBrainService(index, gate=gate)
    raw = "---\ntitle: Fresh\ncollection: policies\nzones: [advisory]\nclassification: internal\napproval_status: approved\nrun_id: run-1\nnote_id: hijack\n---\nhello\n"
    note = load_note(vault / "fresh.md", vault, data=raw.encode())
    service.apply_writeback(_caller(), "working", note)
    assert seen["payload"]["note_id"] == "fresh"
    assert seen["payload"]["content_hash"] == note.content_hash
    assert seen["payload"]["body"] == note.body
    index.sync_vault(vault)
    assert index.get_note("fresh") is not None
    proposal = service.propose(_caller(), "working", {"run_id": "run-1", "text": "next"})
    raw2 = "---\ntitle: Next\ncollection: policies\nzones: [advisory]\nclassification: internal\napproval_status: approved\nrun_id: run-1\n---\nnext\n"
    nxt = load_note(vault / "next.md", vault, data=raw2.encode())
    applied = service.apply_proposal(_caller(), proposal["proposalId"], nxt)
    assert applied["decision_id"] == "d1"
    assert (vault / "next.md").exists()
    with pytest.raises(LookupError):
        service.apply_proposal(_caller(), "missing", nxt)


def test_finding_9_proposal_locks_cover_apply_close_and_playbooks(tmp_path):
    from dataclasses import replace
    from kognos import FirmBrainService
    from kognos.service import ProposeLockedError
    from kognos.vault import load_note
    vault, index = _vault(tmp_path)
    service = FirmBrainService(index, gate=ALLOW)
    locked = replace(_caller(), propose_locked=True)
    note = load_note(vault / "old.md", vault)
    for action in (
        lambda: service.apply_writeback(locked, "working", note),
        lambda: service.append_end_record(locked, vault, "old"),
        lambda: service.create_playbook_draft(locked, "g", "G", "b", "1", "policies", ["advisory"]),
    ):
        with pytest.raises(ProposeLockedError):
            action()


def test_finding_10_closure_audit_keeps_reason_actor_and_time(tmp_path):
    from kognos import FirmBrainService
    vault, index = _vault(tmp_path)
    event = FirmBrainService(index, gate=ALLOW).append_end_record(_caller(), vault, "old", reason="caller-reason")
    assert event["reason"] == "caller-reason"
    assert event["actor"] == "author"
    assert event["action_at"]
    assert event["decision_id"] == "d1"


def test_finding_11_playbook_approver_cannot_be_spoofed(tmp_path):
    from dataclasses import replace
    from kognos import FirmBrainService, SqliteIndex
    vault = tmp_path / "vault"
    vault.mkdir()
    index = SqliteIndex(tmp_path / "db")
    index.sync_vault(vault)
    service = FirmBrainService(index, gate=ALLOW)
    service.create_playbook_draft(_caller(), "guide", "Guide", "body", "1", "policies", ["advisory"])
    service.submit_playbook_for_review(_caller(), "guide", "1")
    with pytest.raises(PermissionError):
        service.publish_playbook(replace(_caller(), caller_id="reviewer"), "guide", "1", approver="anyone")


def test_finding_12_tier_expiry_and_allow_ids_are_enforced(tmp_path):
    from datetime import datetime, timedelta, timezone
    from kognos import CatalogFilter, SqliteIndex
    from kognos.vault import is_active_at, load_note
    with pytest.raises(ValueError):
        validate_tier("institutional", {"knowledge_lead_approval": True}, "author")
    with pytest.raises(PermissionError):
        decide(lambda **kw: {"outcome": "ALLOW"}, action="propose", caller=None, resource="x", tier="working", payload={})
    vault = tmp_path / "vault"
    vault.mkdir()
    past = (datetime.now(timezone.utc) - timedelta(days=1)).isoformat()
    (vault / "wm.md").write_text(f"---\ncollection: policies\nzones: [advisory]\nclassification: internal\napproval_status: approved\nexpires_at: {past}\n---\nsecret working\n")
    index = SqliteIndex()
    index.sync_vault(vault)
    assert index.filter_catalog(CatalogFilter(collections=["policies"], zones=["advisory"], max_classification="internal")) == []
    assert not is_active_at(load_note(vault / "wm.md", vault))


def test_finding_13_future_signals_neither_leak_nor_disappear(tmp_path):
    import base64, json
    from kognos import FirmBrainService, SqliteIndex
    index = SqliteIndex(tmp_path / "db")
    service = FirmBrainService(index)
    caller = _caller()
    service.emit_signal(caller, "now", {"n": 1}, "policies", ["advisory"], occurred_at="2020-01-01")
    service.emit_signal(caller, "future", {"n": 2}, "policies", ["advisory"], occurred_at="2099-01-01")
    leaked = service.list_signals_since(caller, 0, as_of="2099-12-31")
    assert [item["event_type"] for item in leaked["signals"]] == ["now"]
    first = service.list_signals_since(caller, 0, limit=1)
    pending = json.loads(base64.urlsafe_b64decode(first["next_cursor"][3:].encode()).decode())["pending"]
    assert pending == [2]


def test_finding_14_published_playbooks_survive_rebuild_and_deprecation_sticks(tmp_path):
    from dataclasses import replace
    from kognos import FirmBrainService, SqliteIndex
    vault = tmp_path / "vault"
    vault.mkdir()
    index = SqliteIndex(tmp_path / "db")
    index.sync_vault(vault)
    service = FirmBrainService(index, gate=ALLOW)
    reviewer = replace(_caller(), caller_id="reviewer")
    service.create_playbook_draft(_caller(), "guide", "Guide", "body", "1", "policies", ["advisory"])
    service.submit_playbook_for_review(_caller(), "guide", "1")
    published = service.publish_playbook(reviewer, "guide", "1")
    assert published["content_hash"] and published["citation"]["note_id"]
    rebuilt = SqliteIndex(tmp_path / "new.db")
    rebuilt.rebuild_from_vault(vault)
    assert FirmBrainService(rebuilt).get_playbook(_caller(), "guide")["status"] == "published"
    service.deprecate_playbook(reviewer, "guide", "1", reason="old")
    rebuilt2 = SqliteIndex(tmp_path / "newer.db")
    rebuilt2.rebuild_from_vault(vault)
    with pytest.raises(LookupError):
        FirmBrainService(rebuilt2).get_playbook(_caller(), "guide")
    (vault / "future.md").write_text("---\nplaybook_key: later\ncollection: policies\nzones: [advisory]\nclassification: internal\napproval_status: approved\npublished_at: 2099-01-01\nversion: '1'\n---\nfuture\n")
    index.sync_vault(vault)
    with pytest.raises(LookupError):
        service.get_playbook(_caller(), "later")


def test_finding_15_rebuild_does_not_duplicate_closures_and_ledger_removal_reopens(tmp_path):
    from kognos import CatalogFilter, FirmBrainService
    vault, index = _vault(tmp_path)
    service = FirmBrainService(index, gate=ALLOW)
    service.append_end_record(_caller(), vault, "old", "2021-01-01", None, "x")
    before = [item for item in index.list_signals(0, 1000) if item["event_type"] in ("ended", "superseded")]
    index.rebuild_from_vault(vault)
    after = [item for item in index.list_signals(0, 1000) if item["event_type"] in ("ended", "superseded")]
    assert len(after) == len(before) == 1
    next((vault / ".kognos" / "end-records").glob("*.md")).unlink()
    index.sync_vault(vault)
    assert index.get_end_record("old") is None
    assert index.filter_catalog(CatalogFilter(as_of_valid="2023-01-01", as_of_recorded="2024-01-01"))


def test_finding_16_replacement_is_embedded_when_provider_configured(tmp_path):
    from kognos import FirmBrainService, SqliteIndex
    vault, _ = _vault(tmp_path)
    index = SqliteIndex(tmp_path / "vec.db", vectorize=True)
    index.sync_vault(vault)
    FirmBrainService(index, gate=ALLOW).append_end_record(_caller(), vault, "old", supersedes_payload={"note_id": "new", "body": "replacement text"})
    assert index.conn.execute("SELECT 1 FROM vectors WHERE note_id='new'").fetchone()


def test_finding_17_closed_notes_are_inactive_for_ingestion(tmp_path):
    from kognos import FirmBrainService
    from kognos.vault import is_active_at, load_note
    vault, index = _vault(tmp_path)
    FirmBrainService(index, gate=ALLOW).append_end_record(_caller(), vault, "old", "2021-01-01", None, "x")
    assert not is_active_at(load_note(vault / "old.md", vault))


def test_finding_18_emoji_survives_supersede(tmp_path):
    from kognos import FirmBrainService
    from kognos.vault import load_note
    vault, index = _vault(tmp_path)
    FirmBrainService(index, gate=ALLOW).append_end_record(_caller(), vault, "old", supersedes_payload={"note_id": "new", "title": "Hello 😀", "body": "emoji 😀"})
    replacement = load_note(vault / "new.md", vault)
    assert replacement.front_matter.title == "Hello 😀"
    assert "😀" in replacement.body


def test_finding_19_postgres_citations_include_provenance(tmp_path):
    from kognos.adapters.postgres import PostgresAgeIndexBackend
    from kognos.models import CatalogFilter
    from test_step4 import FakePostgresConnection, _graph_note
    index = PostgresAgeIndexBackend(connection=FakePostgresConnection())
    index.index_note(_graph_note(tmp_path, "a", "related:: [[b]]"))
    index.index_note(_graph_note(tmp_path, "b"))
    hits = index.neighbours("a", filters=CatalogFilter(collections=["policies"], zones=["advisory"], max_classification="internal"))
    citation = hits[0].citations[0]
    for key in ("path", "source_ref", "approval_status", "valid_from", "source_kind"):
        assert key in citation
