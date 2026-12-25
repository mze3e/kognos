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


ALLOW = lambda **kw: {"outcome": "ALLOW", "decision_id": "d1", "evidence_id": "e1", "knowledge_lead_approval": "lead-1"}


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
    first = service.list_signals_since(caller)
    service.append_end_record(caller, vault, "old", "2021-01-01", None, "done")
    continued = service.list_signals_since(caller, first["cursor"])
    ended = service.list_signals_since(caller, 0)
    assert any(item.get("event_type") == "ended" and item.get("collection") == "policies" for item in ended["signals"])
    assert any(item.get("event_type") == "ended" for item in continued["signals"])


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
    later = FirmBrainService(index2, gate=ALLOW).append_end_record(_caller(), vault2, "old", future, None, "later")
    assert later["recorded_until"] <= datetime.now(timezone.utc).isoformat()
    assert index2.filter_catalog(CatalogFilter())
    day60 = (datetime.now(timezone.utc) + timedelta(days=60)).date().isoformat()
    assert not index2.filter_catalog(CatalogFilter(as_of_valid=day60))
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
    assert index.get_note("keep") is None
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
    raw = "---\ntitle: Fresh\ncollection: policies\nzones: [advisory]\nclassification: internal\napproval_status: approved\nrun_id: run-1\nexpires_at: 2099-01-01\nnote_id: hijack\n---\nhello\n"
    note = load_note(vault / "fresh.md", vault, data=raw.encode())
    service.apply_writeback(_caller(), "working", note)
    assert seen["payload"]["note_id"] == "fresh"
    assert seen["payload"]["content_hash"] == note.content_hash
    assert seen["payload"]["body"] == note.body
    index.sync_vault(vault)
    assert index.get_note("fresh") is not None
    raw2 = "---\ntitle: Next\ncollection: policies\nzones: [advisory]\nclassification: internal\napproval_status: approved\nrun_id: run-1\nexpires_at: 2099-01-01\n---\nnext\n"
    nxt = load_note(vault / "next.md", vault, data=raw2.encode())
    proposal = service.propose(_caller(), "working", {"run_id": "run-1", "expires_at": "2099-01-01", "text": "next", "note_id": "next", "content_hash": nxt.content_hash})
    applied = service.apply_proposal(_caller(), proposal["proposalId"], nxt)
    assert applied["decision_id"] == "d1"
    assert applied["proposalId"] == proposal["proposalId"]
    assert (vault / "next.md").exists()
    unrelated = load_note(vault / "other.md", vault, data=b"---\ntitle: Other\ncollection: policies\nzones: [advisory]\nclassification: internal\napproval_status: approved\nrun_id: run-1\nexpires_at: 2099-01-01\n---\nharmless meeting summary\n")
    with pytest.raises(PermissionError):
        service.apply_proposal(_caller(), proposal["proposalId"], unrelated)
    assert index.get_proposal(proposal["proposalId"])["payload"]["_applied"] is True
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
        lambda: service.apply_writeback(locked, "institutional", note),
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


def test_blocker_cursor_delivers_out_of_order_pages(tmp_path):
    from kognos import FirmBrainService, SqliteIndex
    index = SqliteIndex(tmp_path / "db")
    service = FirmBrainService(index)
    caller = _caller()
    for i in range(120, 0, -1):
        service.emit_signal(caller, f"s{i}", {"i": i}, "policies", ["advisory"], occurred_at=f"2020-{(i % 12) + 1:02d}-01")
    seen = []
    cursor = None
    for _ in range(6):
        page = service.list_signals_since(caller, cursor, limit=50)
        seen.extend(item["event_type"] for item in page["signals"])
        cursor = page["next_cursor"]
        if not page["has_more"]:
            break
    assert len(seen) == 120 and len(set(seen)) == 120
    assert len(cursor) < 500
    early = service.list_signals_since(caller, as_of="2010-01-01")
    assert early["signals"] == []


def test_blocker_gatedecision_can_close_a_note(tmp_path):
    from kognos import FirmBrainService
    from kognos.writeback import GateDecision
    vault, index = _vault(tmp_path)
    decision = GateDecision(outcome="ALLOW", decision_id="d1", evidence_id="e1", knowledge_lead_approval="lead-1")
    event = FirmBrainService(index, gate=lambda **kw: decision).append_end_record(_caller(), vault, "old", reason="x")
    assert event["knowledge_lead_approval"] == "lead-1"


def test_blocker_rebuild_accepts_edited_ledger(tmp_path):
    import json
    from kognos import FirmBrainService
    vault, index = _vault(tmp_path)
    FirmBrainService(index, gate=ALLOW).append_end_record(_caller(), vault, "old", "2021-01-01", None, "x")
    path = next((vault / ".kognos" / "end-records").glob("*.md"))
    event = json.loads(path.read_text())
    event["reason"] = "edited"
    path.write_text(json.dumps(event) + "\n")
    index.rebuild_from_vault(vault)
    assert index.get_end_record("old")["reason"] == "edited"


def test_finding_6_explicit_current_time_is_accepted(tmp_path):
    from datetime import datetime, timezone
    from kognos import FirmBrainService
    vault, index = _vault(tmp_path)
    now = datetime.now(timezone.utc).isoformat()
    event = FirmBrainService(index, gate=ALLOW).append_end_record(_caller(), vault, "old", "2021-01-01", now, "x")
    assert event["recorded_until"] == now


def test_defect_d_playbooks_collection_is_not_publication(tmp_path):
    from kognos import FirmBrainService, SqliteIndex
    from kognos.vault import load_note
    vault = tmp_path / "vault"
    (vault / "playbooks").mkdir(parents=True)
    index = SqliteIndex(tmp_path / "db")
    index.sync_vault(vault)
    raw = "---\ntitle: Guide\ncollection: playbooks\nzones: [advisory]\nclassification: internal\napproval_status: approved\nexpires_at: 2099-01-01\n---\nauthor body\n"
    note = load_note(vault / "playbooks" / "guide.md", vault, data=raw.encode())
    with pytest.raises(ValueError):
        FirmBrainService(index, gate=ALLOW).apply_writeback(_caller(collections=["policies", "playbooks"]), "working", note)
    (vault / "playbooks" / "guide.md").write_text(raw)
    index.sync_vault(vault)
    with pytest.raises(LookupError):
        FirmBrainService(index).get_playbook(_caller(collections=["policies", "playbooks"]), "guide")


def test_old_invalid_expiry_does_not_break_reads(tmp_path):
    from kognos import CatalogFilter, SqliteIndex
    index = SqliteIndex(tmp_path / "db")
    index.conn.execute("INSERT INTO notes VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                       ("bad", "bad.md", "bad", "", "policies", "internal", "", "", "approved", None, None, "h", None, None, None, None, None, None, None, "b", "---\nclassification: internal\ncollection: policies\nzones: [advisory]\napproval_status: approved\nexpires_at: never\n---\nb\n", "now"))
    index.conn.execute("INSERT INTO note_zones VALUES (?,?)", ("bad", "advisory"))
    index.conn.commit()
    assert index.filter_catalog(CatalogFilter(collections=["policies"], zones=["advisory"], max_classification="internal")) == []


def test_neo4j_supersede_keeps_retention_date(tmp_path):
    from kognos import FirmBrainService
    from kognos.adapters.neo4j import Neo4jIndexBackend
    from kognos.vault import load_note
    from test_step4 import FakeNeo4jDriver
    vault, _ = _vault(tmp_path, extra="retention_date: 2030-01-01\n")
    index = Neo4jIndexBackend(driver=FakeNeo4jDriver())
    index.sync_vault(vault)
    FirmBrainService(index, gate=ALLOW).append_end_record(_caller(), vault, "old", supersedes_payload={"note_id": "new", "body": "next"})
    assert load_note(vault / "new.md", vault).front_matter.retention_date


def test_verified_fact_with_run_id_stays_readable(tmp_path):
    from kognos import CatalogFilter, SqliteIndex
    vault = tmp_path / "vault"
    vault.mkdir()
    (vault / "fact.md").write_text("---\ncollection: policies\nzones: [advisory]\nclassification: internal\napproval_status: approved\nrun_id: run-1\nsource_ref: src\n---\nfact\n")
    index = SqliteIndex()
    index.sync_vault(vault)
    assert [row["note_id"] for row in index.filter_catalog(CatalogFilter(collections=["policies"], zones=["advisory"], max_classification="internal"))] == ["fact"]


def test_playbook_closure_hides_workflow_record(tmp_path):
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
    service.append_end_record(reviewer, vault, published["citation"]["note_id"], reason="closed")
    with pytest.raises(LookupError):
        service.get_playbook(_caller(), "guide")



def test_blocker_a_value_injection_cannot_publish_or_rescope(tmp_path):
    from dataclasses import replace
    from kognos import FirmBrainService
    vault, index = _vault(tmp_path)
    service = FirmBrainService(index, gate=ALLOW)
    title = "Safe\u2028playbook_key: stolen\u2028version: 1\u2028published_at: 2020-01-01"
    service.append_end_record(_caller(), vault, "old", supersedes_payload={"note_id": "new", "title": title, "body": "secret playbook"})
    replacement = __import__("kognos.vault", fromlist=["load_note"]).load_note(vault / "new.md", vault)
    assert replacement.front_matter.title == title
    assert replacement.front_matter.playbook_key in ("", None)
    with pytest.raises(LookupError):
        service.get_playbook(_caller(), "stolen")
    play_root = tmp_path / "play"
    play_root.mkdir()
    vault2 = play_root / "vault"
    vault2.mkdir()
    from kognos import SqliteIndex
    index2 = SqliteIndex(play_root / "db")
    index2.sync_vault(vault2)
    service2 = FirmBrainService(index2, gate=ALLOW)
    source = "ok\u2028collection: public\u2028zones: [other]\u2028classification: public"
    service2.create_playbook_draft(_caller(), "guide", "Guide", "classified body", "1", "policies", ["advisory"], source_ref=source)
    service2.submit_playbook_for_review(_caller(), "guide", "1")
    service2.publish_playbook(replace(_caller(), caller_id="reviewer"), "guide", "1")
    published = __import__("kognos.vault", fromlist=["load_note"]).load_note(next((vault2 / "playbooks").glob("*.md")), vault2)
    assert published.front_matter.collection == "policies"
    assert published.front_matter.zones == ["advisory"]
    assert published.front_matter.classification == "internal"
    with pytest.raises(LookupError):
        service2.get_playbook(replace(_caller(), collections=["public"], zones=["other"], max_classification="public"), "guide")


def test_blocker_b_invalid_expires_at_is_rejected(tmp_path):
    from kognos import CatalogFilter, SqliteIndex
    vault = tmp_path / "vault"
    vault.mkdir()
    (vault / "bad.md").write_text("---\ncollection: policies\nzones: [advisory]\nclassification: internal\napproval_status: approved\nexpires_at: never\n---\nbad\n")
    index = SqliteIndex()
    summary = index.sync_vault(vault)
    assert summary["failed"]
    assert index.stats()["status"] == "degraded"
    assert index.filter_catalog(CatalogFilter(collections=["policies"], zones=["advisory"], max_classification="internal")) == []


def test_blocker_c_apply_writeback_rejects_ledger_paths(tmp_path):
    from kognos import FirmBrainService
    from kognos.vault import load_note
    vault, index = _vault(tmp_path)
    service = FirmBrainService(index, gate=ALLOW)
    raw = "---\ncollection: policies\nzones: [advisory]\nclassification: internal\napproval_status: approved\nexpires_at: 2099-01-01\n---\nx\n"
    note = load_note(vault / ".kognos/end-records/x.md", vault, data=raw.encode())
    with pytest.raises(ValueError):
        service.apply_writeback(_caller(), "working", note)
    index.sync_vault(vault)
    assert index.get_note("old") is not None


def test_blocker_d_apply_writeback_cannot_publish_playbooks(tmp_path):
    from kognos import FirmBrainService
    from kognos.vault import load_note
    vault, index = _vault(tmp_path)
    seen = {}
    def gate(**kwargs):
        seen.update(kwargs)
        return ALLOW(**kwargs)
    service = FirmBrainService(index, gate=gate)
    raw = "---\ntitle: Mine\ncollection: policies\nzones: [advisory]\nclassification: internal\napproval_status: approved\nplaybook_key: mine\nversion: 1\npublished_at: 2020-01-01\nexpires_at: 2099-01-01\n---\nauthor body\n"
    note = load_note(vault / "mine.md", vault, data=raw.encode())
    with pytest.raises(ValueError):
        service.apply_writeback(_caller(), "working", note)
    with pytest.raises(LookupError):
        service.get_playbook(_caller(), "mine")


def test_defect_e_expired_playbooks_are_not_served(tmp_path):
    from datetime import datetime, timedelta, timezone
    from dataclasses import replace
    from kognos import FirmBrainService, SqliteIndex
    vault = tmp_path / "vault"
    vault.mkdir()
    index = SqliteIndex(tmp_path / "db")
    index.sync_vault(vault)
    service = FirmBrainService(index, gate=ALLOW)
    future = (datetime.now(timezone.utc) + timedelta(days=2)).isoformat()
    service.create_playbook_draft(_caller(), "guide", "Guide", "body", "1", "policies", ["advisory"], valid_to=future)
    service.submit_playbook_for_review(_caller(), "guide", "1")
    service.publish_playbook(replace(_caller(), caller_id="reviewer"), "guide", "1")
    path = next((vault / "playbooks").glob("*.md"))
    text = path.read_text().replace(future, "2020-01-02T00:00:00+00:00")
    path.write_text(text)
    index.sync_vault(vault)
    with pytest.raises(LookupError):
        service.get_playbook(_caller(), "guide")


def test_defect_g_and_finding_5_cursors_survive_backdates_and_as_of(tmp_path):
    from kognos import FirmBrainService
    vault, index = _vault(tmp_path)
    service = FirmBrainService(index, gate=ALLOW)
    caller = _caller()
    first = service.list_signals_since(caller, limit=1)
    service.emit_signal(caller, "one", {"n": 1}, "policies", ["advisory"], occurred_at="2020-02-01")
    page = service.list_signals_since(caller, first["cursor"], limit=1)
    service.emit_signal(caller, "backdated", {"n": 0}, "policies", ["advisory"], occurred_at="2019-01-01")
    later = service.list_signals_since(caller, page["next_cursor"], limit=10)
    assert any(item.get("event_type") == "backdated" for item in later["signals"])
    service.list_signals_since(caller, page["next_cursor"], as_of="2026-01-01")


def test_defect_h_failed_deprecation_can_be_retried(tmp_path):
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
    service.publish_playbook(reviewer, "guide", "1")
    ledger = vault / ".kognos" / "end-records"
    ledger.parent.mkdir(parents=True, exist_ok=True)
    ledger.write_text("not-a-dir")
    with pytest.raises(Exception):
        service.deprecate_playbook(reviewer, "guide", "1", reason="old")
    assert service._playbooks()[("guide", "1")]["status"] == "published"
    ledger.unlink()
    service.deprecate_playbook(reviewer, "guide", "1", reason="old")
    rebuilt = SqliteIndex(tmp_path / "fresh.db")
    rebuilt.rebuild_from_vault(vault)
    with pytest.raises(LookupError):
        FirmBrainService(rebuilt).get_playbook(_caller(), "guide")


def test_defect_i_supersede_keeps_expiry_and_retention(tmp_path):
    from datetime import datetime, timedelta, timezone
    from kognos import FirmBrainService
    from kognos.vault import load_note
    future = (datetime.now(timezone.utc) + timedelta(days=2)).isoformat()
    vault, index = _vault(tmp_path, extra=f"expires_at: {future}\nretention_date: 2030-01-01\n")
    FirmBrainService(index, gate=ALLOW).append_end_record(_caller(), vault, "old", supersedes_payload={"note_id": "new", "body": "next"})
    replacement = load_note(vault / "new.md", vault)
    assert replacement.front_matter.extra.get("expires_at")
    assert replacement.front_matter.retention_date == "2030-01-01"


def test_defect_j_sync_emits_closure_signals(tmp_path):
    from kognos.vault import write_end_record
    vault, index = _vault(tmp_path)
    write_end_record(vault, {"note_id": "old", "valid_to": "2023-01-01", "recorded_until": "2024-01-01", "collection": "policies", "zones": ["advisory"], "classification": "internal", "approval_status": "approved", "occurred_at": "2024-01-01"})
    index.sync_vault(vault)
    assert any(item.get("event_type") in ("ended", "superseded") for item in index.list_signals(0, 100))
    before = len([item for item in index.list_signals(0, 100) if item.get("event_type") in ("ended", "superseded")])
    index.rebuild_from_vault(vault)
    after = len([item for item in index.list_signals(0, 100) if item.get("event_type") in ("ended", "superseded")])
    assert after == before


def test_finding_4_neo4j_normalizes_space_separated_closure_dates(tmp_path):
    from kognos.adapters.neo4j import Neo4jIndexBackend
    from kognos.models import CatalogFilter
    from kognos.vault import write_end_record
    from test_step4 import FakeNeo4jDriver
    vault = tmp_path / "vault"
    vault.mkdir()
    (vault / "a.md").write_text("---\ncollection: policies\nzones: [advisory]\nclassification: internal\napproval_status: approved\nvalid_from: 2020-01-01\nrecorded_at: 2020-01-01\n---\nhello\n")
    index = Neo4jIndexBackend(driver=FakeNeo4jDriver())
    index.sync_vault(vault)
    write_end_record(vault, {"note_id": "a", "valid_to": "2023-01-01 10:00", "recorded_until": "2024-01-01"})
    index.sync_vault(vault)
    index.filter_catalog(CatalogFilter(collections=["policies"], zones=["advisory"], max_classification="internal"))


def test_finding_7_edited_ledger_degrades_health_and_applies_deletes(tmp_path):
    import json
    from kognos import FirmBrainService
    vault, index = _vault(tmp_path)
    FirmBrainService(index, gate=ALLOW).append_end_record(_caller(), vault, "old", "2021-01-01", None, "x")
    path = next((vault / ".kognos" / "end-records").glob("*.md"))
    event = json.loads(path.read_text())
    event["reason"] = "edited"
    path.write_text(json.dumps(event) + "\n")
    (vault / "old.md").unlink()
    with pytest.raises(ValueError):
        index.sync_vault(vault)
    assert index.stats()["status"] == "degraded"
    assert index.get_note("old") is None


def test_finding_12_closure_requires_lead_approval_and_run_memory_expires(tmp_path):
    from kognos import CatalogFilter, FirmBrainService, SqliteIndex
    vault, index = _vault(tmp_path)
    service = FirmBrainService(index, gate=lambda **kw: {"outcome": "ALLOW", "decision_id": "d1", "evidence_id": "e1"})
    with pytest.raises(ValueError):
        service.append_end_record(_caller(), vault, "old", reason="x")
    memory = tmp_path / "memory"
    memory.mkdir()
    (memory / "wm.md").write_text("---\ncollection: policies\nzones: [advisory]\nclassification: internal\napproval_status: approved\nrun_id: run-1\n---\nworking\n")
    store = SqliteIndex()
    store.sync_vault(memory)
    assert store.filter_catalog(CatalogFilter(collections=["policies"], zones=["advisory"], max_classification="internal")) == []


def test_finding_14_rebuilt_versions_keep_approver_and_can_deprecate(tmp_path):
    from dataclasses import replace
    from kognos import FirmBrainService, SqliteIndex
    vault = tmp_path / "vault"
    vault.mkdir()
    index = SqliteIndex(tmp_path / "db")
    index.sync_vault(vault)
    service = FirmBrainService(index, gate=ALLOW)
    reviewer = replace(_caller(), caller_id="reviewer")
    for version in ("1", "2"):
        service.create_playbook_draft(_caller(), "guide", "Guide", f"body {version}", version, "policies", ["advisory"])
        service.submit_playbook_for_review(_caller(), "guide", version)
        service.publish_playbook(reviewer, "guide", version)
    rebuilt = SqliteIndex(tmp_path / "new.db")
    rebuilt.rebuild_from_vault(vault)
    fresh = FirmBrainService(rebuilt, gate=ALLOW)
    first = fresh.get_playbook(_caller(), "guide", version="1")
    second = fresh.get_playbook(_caller(), "guide", version="2")
    assert first["version"] == "1" and second["approver"] == "reviewer"
    fresh.deprecate_playbook(reviewer, "guide", "2", reason="old")
    with pytest.raises(LookupError):
        fresh.get_playbook(_caller(), "guide", version="2")


def _live_index(kind, tmp_path):
    import os, uuid
    if kind == "sqlite":
        from kognos import SqliteIndex
        return SqliteIndex(tmp_path / "db")
    if kind == "postgres":
        dsn = os.environ.get("KOGNOS_TEST_POSTGRES_DSN")
        if not dsn:
            pytest.skip("KOGNOS_TEST_POSTGRES_DSN is not set")
        from kognos.adapters.postgres import PostgresAgeIndexBackend
        index = PostgresAgeIndexBackend(dsn=dsn, graph_name="t_" + uuid.uuid4().hex)
        index.ensure_schema()
        return index
    uri = os.environ.get("KOGNOS_TEST_NEO4J_URI")
    if not uri:
        pytest.skip("KOGNOS_TEST_NEO4J_URI is not set")
    from kognos.adapters.neo4j import Neo4jIndexBackend
    index = Neo4jIndexBackend(uri=uri, auth=(os.environ.get("KOGNOS_TEST_NEO4J_USER", "neo4j"), os.environ.get("KOGNOS_TEST_NEO4J_PASSWORD", "")), index_id="t_" + uuid.uuid4().hex)
    index.ensure_schema()
    return index


@pytest.mark.parametrize("kind", ["sqlite", "postgres", "neo4j"])
def test_rereview3_ledger_run_id_expiry_and_rebuild(tmp_path, kind):
    from datetime import datetime, timezone
    from kognos import CatalogFilter, FirmBrainService
    vault, _ = None, None
    vault = tmp_path / "vault"
    vault.mkdir()
    (vault / "old.md").write_text("---\ncollection: policies\nzones: [advisory]\nclassification: internal\napproval_status: approved\nrecorded_at: 2020-01-01\n---\nold\n")
    (vault / "fact.md").write_text("---\ncollection: policies\nzones: [advisory]\nclassification: internal\napproval_status: approved\nrun_id: run-1\nsource_ref: src\nverifier: other\n---\nfact\n")
    (vault / "rel.md").write_text("---\ncollection: policies\nzones: [advisory]\nclassification: internal\napproval_status: approved\nrun_id: run-2\nverifier: other\n---\nrelationship\n")
    (vault / "memory.md").write_text("---\ncollection: policies\nzones: [advisory]\nclassification: internal\napproval_status: approved\nrun_id: run-3\nexpires_at: 2020-01-01\n---\nmemory\n")
    index = _live_index(kind, tmp_path)
    try:
        index.sync_vault(vault)
        service = FirmBrainService(index, gate=ALLOW)
        caller = _caller()
        rows = {row["note_id"] for row in index.filter_catalog(CatalogFilter(collections=["policies"], zones=["advisory"], max_classification="internal"))}
        assert "fact" in rows and "rel" in rows and "memory" not in rows
        service.append_end_record(caller, vault, "old", "2021-01-01", None, "closed")
        with pytest.raises(LookupError):
            service.get_passage(caller, "old")
        index.rebuild_from_vault(vault)
        with pytest.raises(LookupError):
            FirmBrainService(index).get_passage(caller, "old")
        assert datetime.now(timezone.utc)
    finally:
        if kind != "sqlite":
            index.close()


def test_rereview3_neo4j_ledger_conflict_commits_deletion(tmp_path):
    import json, os
    uri = os.environ.get("KOGNOS_TEST_NEO4J_URI")
    if not uri:
        pytest.skip("KOGNOS_TEST_NEO4J_URI is not set")
    from kognos import FirmBrainService
    vault = tmp_path / "vault"
    vault.mkdir()
    (vault / "keep.md").write_text("---\ncollection: policies\nzones: [advisory]\nclassification: internal\napproval_status: approved\n---\nkeep\n")
    (vault / "gone.md").write_text("---\ncollection: policies\nzones: [advisory]\nclassification: internal\napproval_status: approved\n---\ngone\n")
    index = _live_index("neo4j", tmp_path)
    try:
        index.sync_vault(vault)
        FirmBrainService(index, gate=ALLOW).append_end_record(_caller(), vault, "keep", "2021-01-01", None, "x")
        path = next((vault / ".kognos" / "end-records").glob("*.md"))
        event = json.loads(path.read_text())
        event["reason"] = "edited"
        path.write_text(json.dumps(event) + "\n")
        (vault / "gone.md").unlink()
        with pytest.raises(ValueError, match="Invalid closure ledger"):
            index.sync_vault(vault)
        assert index.get_note("gone") is None
        assert index.stats()["status"] == "degraded"
    finally:
        index.close()


def test_rereview3_neo4j_empty_source_ref_hides_run_memory(tmp_path):
    import os
    if not os.environ.get("KOGNOS_TEST_NEO4J_URI"):
        pytest.skip("KOGNOS_TEST_NEO4J_URI is not set")
    from kognos import CatalogFilter
    vault = tmp_path / "vault"
    vault.mkdir()
    (vault / "wm.md").write_text("---\ncollection: policies\nzones: [advisory]\nclassification: internal\napproval_status: approved\nrun_id: run-1\n---\nworking\n")
    index = _live_index("neo4j", tmp_path)
    try:
        index.sync_vault(vault)
        rows = index.filter_catalog(CatalogFilter(collections=["policies"], zones=["advisory"], max_classification="internal"))
        assert rows == []
    finally:
        index.close()


def test_rereview3_upgrade_reindexes_unchanged_expiry(tmp_path):
    from kognos import CatalogFilter
    vault = tmp_path / "vault"
    vault.mkdir()
    (vault / "wm.md").write_text("---\ncollection: policies\nzones: [advisory]\nclassification: internal\napproval_status: approved\nexpires_at: 2020-01-01\n---\nold\n")
    from test_step4 import FakeNeo4jDriver
    from kognos.adapters.neo4j import Neo4jIndexBackend
    driver = FakeNeo4jDriver()
    index = Neo4jIndexBackend(driver=driver, index_id="upgrade")
    index.ensure_schema()
    index.sync_vault(vault)
    driver.notes[("upgrade", "wm")]["expires_at"] = None
    driver.meta.pop(("upgrade", "parser_version"), None)
    index.sync_vault(vault)
    rows = index.filter_catalog(CatalogFilter(collections=["policies"], zones=["advisory"], max_classification="internal"))
    assert rows == []


def test_rereview3_mixed_cursor_keeps_note_events(tmp_path):
    from datetime import datetime, timezone
    from kognos import FirmBrainService, SqliteIndex
    vault = tmp_path / "vault"
    vault.mkdir()
    index = SqliteIndex(tmp_path / "db")
    index.sync_vault(vault)
    service = FirmBrainService(index)
    caller = _caller()
    service.emit_signal(caller, "today", {"n": 1}, "policies", ["advisory"])
    first = service.list_signals_since(caller)
    today = datetime.now(timezone.utc).date().isoformat()
    (vault / "note.md").write_text(f"---\ncollection: policies\nzones: [advisory]\nclassification: internal\napproval_status: approved\nrecorded_at: {today}\n---\nnew note\n")
    index.sync_vault(vault)
    later = service.list_signals_since(caller, first["next_cursor"])
    assert any(item.get("note_id") == "note" for item in later["signals"])


def test_rereview3_fresh_corrupt_ledger_hides_notes(tmp_path):
    from kognos import FirmBrainService, SqliteIndex
    vault = tmp_path / "vault"
    vault.mkdir()
    (vault / "closed.md").write_text("---\ncollection: policies\nzones: [advisory]\nclassification: internal\napproval_status: approved\n---\nsecret\n")
    ledger = vault / ".kognos" / "end-records"
    ledger.mkdir(parents=True)
    (ledger / "bad.md").write_text("{")
    index = SqliteIndex(tmp_path / "db")
    with pytest.raises(ValueError, match="Invalid closure ledger"):
        index.sync_vault(vault)
    assert index.get_note("closed") is None
    with pytest.raises(LookupError):
        FirmBrainService(index).get_passage(_caller(), "closed")


def test_rereview3_non_superuser_keeps_caller_transaction():
    import os
    reader = os.environ.get("KOGNOS_TEST_POSTGRES_READER_DSN")
    if not reader:
        pytest.skip("KOGNOS_TEST_POSTGRES_READER_DSN is not set")
    import psycopg
    from kognos.adapters.postgres import PostgresAgeIndexBackend
    conn = psycopg.connect(reader)
    try:
        # The point is a role that cannot load AGE; a superuser here would prove nothing.
        with pytest.raises(psycopg.Error):
            conn.execute("LOAD 'age'")
        conn.rollback()
        conn.execute("CREATE TEMP TABLE r3_probe (id int)")
        conn.commit()
        conn.execute("INSERT INTO r3_probe VALUES (1)")
        PostgresAgeIndexBackend(connection=conn, graph_name="r3_reader")
        conn.commit()
        assert conn.execute("SELECT count(*) FROM r3_probe").fetchone()[0] == 1
    finally:
        conn.close()


def test_rereview3_planned_closure_keeps_playbook(tmp_path):
    from datetime import datetime, timedelta, timezone
    from kognos import FirmBrainService, SqliteIndex
    vault = tmp_path / "vault"
    vault.mkdir()
    index = SqliteIndex(tmp_path / "db")
    index.sync_vault(vault)
    service = FirmBrainService(index, gate=ALLOW)
    caller = _caller(collections=["policies", "playbooks"])
    service.create_playbook_draft(caller, "guide", "Guide", "body", "1", "policies", ["advisory"])
    service.submit_playbook_for_review(caller, "guide", "1")
    reviewer = _caller(caller_id="reviewer", collections=["policies", "playbooks"])
    published = service.publish_playbook(reviewer, "guide", "1")
    future = (datetime.now(timezone.utc) + timedelta(days=30)).isoformat()
    service.append_end_record(reviewer, vault, published["citation"]["note_id"], future, None, "later")
    assert service.get_playbook(caller, "guide")["key"] == "guide"


def test_rereview3_playbook_key_without_published_at_is_served(tmp_path):
    from kognos import FirmBrainService, SqliteIndex
    vault = tmp_path / "vault"
    vault.mkdir()
    (vault / "play.md").write_text("---\nplaybook_key: sample\ncollection: policies\nzones: [advisory]\nclassification: internal\napproval_status: approved\n---\nhello\n")
    index = SqliteIndex(tmp_path / "db")
    index.sync_vault(vault)
    assert FirmBrainService(index).get_playbook(_caller(), "sample")["key"] == "sample"


def test_rereview3_backdated_signal_does_not_replay(tmp_path):
    from kognos import FirmBrainService, SqliteIndex
    index = SqliteIndex(tmp_path / "db")
    service = FirmBrainService(index)
    caller = _caller()
    for i in range(5):
        service.emit_signal(caller, f"s{i}", {"i": i}, "policies", ["advisory"], occurred_at=f"2020-01-0{i+1}")
    first = service.list_signals_since(caller)
    service.emit_signal(caller, "back", {"i": -1}, "policies", ["advisory"], occurred_at="2019-01-01")
    second = service.list_signals_since(caller, first["next_cursor"])
    assert [item["event_type"] for item in second["signals"]] == ["back"]
    third = service.list_signals_since(caller, second["next_cursor"])
    assert third["signals"] == []


def test_rereview3_malformed_v4_cursor_is_invalid():
    from kognos import FirmBrainService, SqliteIndex
    import base64, json
    service = FirmBrainService(SqliteIndex())
    with pytest.raises(ValueError, match="Invalid cursor"):
        service.list_signals_since(_caller(), "v4:!!!!")
    for prefix in ("v4:", "v5:", "v6:"):
        for payload in ({"legacy_after": [1, 2, 3]}, {"after_key": "abc"}):
            cursor = prefix + base64.urlsafe_b64encode(json.dumps(payload).encode()).decode()
            with pytest.raises(ValueError, match="Invalid cursor"):
                service.list_signals_since(_caller(), cursor)


def test_rereview3_step4_neo4j_index_reindexes_on_sync(tmp_path):
    import os
    if not os.environ.get("KOGNOS_TEST_NEO4J_URI"):
        pytest.skip("KOGNOS_TEST_NEO4J_URI is not set")
    from kognos import CatalogFilter
    vault = tmp_path / "vault"
    vault.mkdir()
    (vault / "wm.md").write_text("---\ncollection: policies\nzones: [advisory]\nclassification: internal\napproval_status: approved\nexpires_at: 2020-01-01\n---\nold\n")
    index = _live_index("neo4j", tmp_path)
    try:
        index.sync_vault(vault)
        index._run("MATCH (n:KognosNote {index_id: $index_id, note_id: 'wm'}) SET n.expires_at = null")
        index._run("MATCH (m:KognosMeta {index_id: $index_id, key: 'parser_version'}) DELETE m")
        index.sync_vault(vault)
        rows = index.filter_catalog(CatalogFilter(collections=["policies"], zones=["advisory"], max_classification="internal"))
        assert rows == []
    finally:
        index.close()


def test_rereview3_search_path_survives_caller_rollback():
    import os
    dsn = os.environ.get("KOGNOS_TEST_POSTGRES_DSN")
    if not dsn:
        pytest.skip("KOGNOS_TEST_POSTGRES_DSN is not set")
    import psycopg
    from kognos.adapters.postgres import PostgresAgeIndexBackend
    conn = psycopg.connect(dsn)
    try:
        seed = psycopg.connect(dsn)
        PostgresAgeIndexBackend(connection=seed, graph_name="r3_path").ensure_schema()
        seed.commit()
        seed.close()
        conn.execute("SELECT 1")
        index = PostgresAgeIndexBackend(connection=conn, graph_name="r3_path")
        conn.rollback()
        index.remove_note("missing")
    finally:
        conn.close()


def test_rereview3_adapter_rebuild_rejects_bad_note(tmp_path):
    from test_step4 import FakePostgresConnection
    from kognos.adapters.postgres import PostgresAgeIndexBackend
    vault = tmp_path / "vault"
    vault.mkdir()
    (vault / "bad.md").write_text("---\ncollection: [\n")
    index = PostgresAgeIndexBackend(connection=FakePostgresConnection())
    with pytest.raises(ValueError):
        index.rebuild_from_vault(vault)


NOTE = "---\ncollection: policies\nzones: [advisory]\nclassification: internal\napproval_status: approved\n---\nbody\n"


@pytest.mark.parametrize("kind", ["sqlite", "postgres", "neo4j"])
def test_rereview4_future_signal_does_not_stop_feed(tmp_path, kind):
    from kognos import FirmBrainService
    index = _live_index(kind, tmp_path)
    try:
        service = FirmBrainService(index)
        service.emit_signal(_caller(collections=["hr"]), "future", {"n": 1}, "hr", ["advisory"], occurred_at="2099-01-01")
        service.emit_signal(_caller(), "now", {"n": 2}, "policies", ["advisory"])
        page = service.list_signals_since(_caller())
        assert [item["event_type"] for item in page["signals"]] == ["now"]
        assert page["has_more"] is False
    finally:
        if kind != "sqlite":
            index.close()


@pytest.mark.parametrize("kind", ["sqlite", "postgres", "neo4j"])
def test_rereview4_upgrade_interrupted_by_ledger_error(tmp_path, kind):
    from kognos import CatalogFilter
    vault = tmp_path / "vault"
    vault.mkdir()
    (vault / "wm.md").write_text("---\ncollection: policies\nzones: [advisory]\nclassification: internal\napproval_status: approved\nexpires_at: 2020-01-01\n---\nold\n")
    index = _live_index(kind, tmp_path)
    try:
        index.sync_vault(vault)
        if kind == "sqlite":
            index.conn.execute("DELETE FROM metadata WHERE key='parser_version'")
            index.conn.execute("UPDATE notes SET raw_text=raw_text")
            index.conn.commit()
        elif kind == "postgres":
            index._execute("DELETE FROM kognos_meta WHERE graph_name=%s AND key='parser_version'", (index.graph_name,))
            index.conn.commit()
        else:
            index._run("MATCH (m:KognosMeta {index_id: $index_id, key: 'parser_version'}) DELETE m")
            index._run("MATCH (n:KognosNote {index_id: $index_id, note_id: 'wm'}) SET n.expires_at = null")
        ledger = vault / ".kognos" / "end-records"
        ledger.mkdir(parents=True)
        bad = ledger / "bad.md"
        bad.write_text("{")
        with pytest.raises(ValueError, match="Invalid closure ledger"):
            index.sync_vault(vault)
        bad.unlink()
        summary = index.sync_vault(vault)
        assert summary["updated"] >= 1
        rows = index.filter_catalog(CatalogFilter(collections=["policies"], zones=["advisory"], max_classification="internal"))
        assert rows == []
    finally:
        if kind != "sqlite":
            index.close()


@pytest.mark.parametrize("kind", ["sqlite", "postgres", "neo4j"])
def test_rereview4_withdrawn_note_hidden_during_ledger_conflict(tmp_path, kind):
    from kognos import CatalogFilter
    vault = tmp_path / "vault"
    vault.mkdir()
    (vault / "note.md").write_text(NOTE)
    index = _live_index(kind, tmp_path)
    try:
        index.sync_vault(vault)
        (vault / "note.md").write_text(NOTE.replace("approved", "withdrawn"))
        ledger = vault / ".kognos" / "end-records"
        ledger.mkdir(parents=True)
        (ledger / "bad.md").write_text("{")
        with pytest.raises(ValueError, match="Invalid closure ledger"):
            index.sync_vault(vault)
        rows = index.filter_catalog(CatalogFilter(collections=["policies"], zones=["advisory"], max_classification="internal"))
        assert rows == []
    finally:
        if kind != "sqlite":
            index.close()


@pytest.mark.parametrize("kind", ["sqlite", "postgres", "neo4j"])
def test_rereview4_early_deprecation_survives_fresh_index(tmp_path, kind):
    from kognos import FirmBrainService
    vault = tmp_path / "vault"
    vault.mkdir()
    index = _live_index(kind, tmp_path)
    caller = _caller(collections=["policies", "playbooks"])
    reviewer = _caller(caller_id="reviewer", collections=["policies", "playbooks"])
    try:
        index.sync_vault(vault)
        service = FirmBrainService(index, gate=ALLOW)
        service.create_playbook_draft(caller, "guide", "Guide", "body", "1", "policies", ["advisory"])
        service.submit_playbook_for_review(caller, "guide", "1")
        published = service.publish_playbook(reviewer, "guide", "1")
        service.append_end_record(reviewer, vault, published["citation"]["note_id"], "2099-01-01", None, "later")
        service.deprecate_playbook(reviewer, "guide", "1", reason="early")
        with pytest.raises(LookupError):
            service.get_playbook(caller, "guide")
    finally:
        if kind != "sqlite":
            index.close()
    (tmp_path / "fresh").mkdir()
    fresh = _live_index(kind, tmp_path / "fresh")
    try:
        fresh.rebuild_from_vault(vault)
        with pytest.raises(LookupError):
            FirmBrainService(fresh).get_playbook(caller, "guide")
    finally:
        if kind != "sqlite":
            fresh.close()


def test_rereview4_autocommit_postgres_connection():
    import os
    if not os.environ.get("KOGNOS_TEST_POSTGRES_DSN"):
        pytest.skip("KOGNOS_TEST_POSTGRES_DSN is not set")
    import psycopg
    from kognos import CatalogFilter
    from kognos.adapters.postgres import PostgresAgeIndexBackend
    conn = psycopg.connect(os.environ["KOGNOS_TEST_POSTGRES_DSN"], autocommit=True)
    try:
        PostgresAgeIndexBackend(connection=conn, graph_name="r4_auto").ensure_schema()
    finally:
        conn.close()
    second = psycopg.connect(os.environ["KOGNOS_TEST_POSTGRES_DSN"], autocommit=True)
    try:
        PostgresAgeIndexBackend(connection=second, graph_name="r4_auto").remove_note("missing")
    finally:
        second.close()


@pytest.mark.parametrize("kind", ["sqlite", "postgres", "neo4j"])
def test_rereview4_same_day_note_is_delivered(tmp_path, kind):
    from kognos import FirmBrainService
    vault = tmp_path / "vault"
    vault.mkdir()
    index = _live_index(kind, tmp_path)
    try:
        index.sync_vault(vault)
        service = FirmBrainService(index)
        (vault / "mm.md").write_text("---\nontology_class: Signal\ncollection: policies\nzones: [advisory]\nclassification: internal\napproval_status: approved\nrecorded_at: 2020-01-01\n---\nmm\n")
        index.sync_vault(vault)
        first = service.list_signals_since(_caller())
        (vault / "aa.md").write_text("---\nontology_class: Signal\ncollection: policies\nzones: [advisory]\nclassification: internal\napproval_status: approved\nrecorded_at: 2020-01-01\n---\naa\n")
        index.sync_vault(vault)
        later = service.list_signals_since(_caller(), first["next_cursor"])
        assert any(item.get("note_id") == "aa" for item in later["signals"])
    finally:
        if kind != "sqlite":
            index.close()


@pytest.mark.parametrize("kind", ["sqlite", "postgres", "neo4j"])
def test_rereview4_fresh_closure_without_scope_is_visible(tmp_path, kind):
    import json
    from kognos import FirmBrainService
    vault = tmp_path / "vault"
    vault.mkdir()
    (vault / "old.md").write_text("---\ncollection: policies\nzones: [advisory]\nclassification: internal\napproval_status: approved\nrecorded_at: 2020-01-01\n---\nold\n")
    index = _live_index(kind, tmp_path)
    try:
        index.sync_vault(vault)
        FirmBrainService(index, gate=ALLOW).append_end_record(_caller(), vault, "old", "2021-01-01", None, "x")
        path = next((vault / ".kognos" / "end-records").glob("*.md"))
        event = json.loads(path.read_text())
        for key in ("collection", "zones", "classification", "approval_status"):
            event.pop(key, None)
        path.write_text(json.dumps(event) + "\n")
    finally:
        if kind != "sqlite":
            index.close()
    (tmp_path / "fresh").mkdir()
    fresh = _live_index(kind, tmp_path / "fresh")
    try:
        fresh.sync_vault(vault)
        page = FirmBrainService(fresh).list_signals_since(_caller())
        assert any(item.get("event_type") == "ended" for item in page["signals"])
    finally:
        if kind != "sqlite":
            fresh.close()


@pytest.mark.parametrize("kind", ["postgres", "neo4j"])
def test_rereview4_failed_rebuild_marks_health_degraded(tmp_path, kind):
    vault = tmp_path / "vault"
    vault.mkdir()
    (vault / "ok.md").write_text(NOTE)
    index = _live_index(kind, tmp_path)
    try:
        index.sync_vault(vault)
        (vault / "bad.md").write_text("---\ncollection: [\n")
        with pytest.raises(ValueError):
            index.rebuild_from_vault(vault)
        assert index.stats()["status"] == "degraded"
    finally:
        index.close()


def test_rereview4_neo4j_space_separated_expiry_does_not_raise(tmp_path):
    import os
    if not os.environ.get("KOGNOS_TEST_NEO4J_URI"):
        pytest.skip("KOGNOS_TEST_NEO4J_URI is not set")
    from kognos import CatalogFilter
    index = _live_index("neo4j", tmp_path)
    try:
        index._run("MERGE (n:KognosNote {index_id: $index_id, note_id: 'wm'}) SET n.indexed = true, n.collection = 'policies', n.zones = ['advisory'], n.classification = 'internal', n.approval_status = 'approved', n.expires_at = '2020-01-01 10:00'")
        rows = index.filter_catalog(CatalogFilter(collections=["policies"], zones=["advisory"], max_classification="internal"))
        assert rows == []
        index._run("MATCH (n:KognosNote {index_id: $index_id, note_id: 'wm'}) SET n.expires_at = '2026-02-30'")
        rows = index.filter_catalog(CatalogFilter(collections=["policies"], zones=["advisory"], max_classification="internal"))
        assert rows == []
    finally:
        index.close()


@pytest.mark.parametrize("kind", ["sqlite", "postgres", "neo4j"])
def test_rereview5_due_signals_beyond_page_limit(tmp_path, kind):
    from datetime import datetime, timedelta, timezone
    import time
    from kognos import FirmBrainService
    index = _live_index(kind, tmp_path)
    try:
        service = FirmBrainService(index)
        due = (datetime.now(timezone.utc) + timedelta(seconds=1)).isoformat()
        for i in range(5):
            service.emit_signal(_caller(), f"s{i}", {"i": i}, "policies", ["advisory"], occurred_at=due)
        for i in range(3):
            service.emit_signal(_caller(), f"current{i}", {"i": i}, "policies", ["advisory"])
        first = service.list_signals_since(_caller(), limit=2)
        time.sleep(1.2)
        seen = [item["event_type"] for item in first["signals"]]
        cursor = first["next_cursor"]
        for _ in range(6):
            page = service.list_signals_since(_caller(), cursor, limit=2)
            seen.extend(item["event_type"] for item in page["signals"])
            cursor = page["next_cursor"]
            if not page["has_more"]:
                break
        assert sorted(seen) == [f"current{i}" for i in range(3)] + [f"s{i}" for i in range(5)]
    finally:
        if kind != "sqlite":
            index.close()


@pytest.mark.parametrize("kind", ["sqlite", "postgres", "neo4j"])
def test_rereview5_revised_note_is_announced(tmp_path, kind):
    from kognos import FirmBrainService
    vault = tmp_path / "vault"
    vault.mkdir()
    (vault / "n.md").write_text("---\nontology_class: Signal\ncollection: policies\nzones: [advisory]\nclassification: internal\napproval_status: approved\nrecorded_at: 2020-01-01\n---\none\n")
    index = _live_index(kind, tmp_path)
    try:
        index.sync_vault(vault)
        service = FirmBrainService(index)
        first = service.list_signals_since(_caller())
        (vault / "n.md").write_text("---\nontology_class: Signal\ncollection: policies\nzones: [advisory]\nclassification: internal\napproval_status: approved\nrecorded_at: 2021-01-01\n---\ntwo\n")
        index.sync_vault(vault)
        later = service.list_signals_since(_caller(), first["next_cursor"])
        assert any(str(item.get("timestamp", "")).startswith("2021-01-01") for item in later["signals"])
    finally:
        if kind != "sqlite":
            index.close()


@pytest.mark.parametrize("kind", ["sqlite", "postgres", "neo4j"])
def test_rereview5_main_cursor_does_not_replay(tmp_path, kind):
    import base64, json
    from kognos import FirmBrainService
    vault = tmp_path / "vault"
    vault.mkdir()
    for name, day in (("a", "1"), ("b", "2"), ("c", "3")):
        (vault / f"{name}.md").write_text(f"---\nontology_class: Signal\ncollection: policies\nzones: [advisory]\nclassification: internal\napproval_status: approved\nrecorded_at: 2020-01-0{day}\n---\n{name}\n")
    index = _live_index(kind, tmp_path)
    try:
        index.sync_vault(vault)
        service = FirmBrainService(index)
        events = service._legacy_signals_since(_caller(), limit=10)["signals"]
        cursor = base64.urlsafe_b64encode(json.dumps([events[0]["timestamp"], events[0]["note_id"], events[0]["field"]]).encode()).decode()
        later = service.list_signals_since(_caller(), cursor)
        ids = [item["note_id"] for item in later["signals"]]
        assert events[0]["note_id"] not in ids
        assert set(ids) == {item["note_id"] for item in events[1:]}
    finally:
        if kind != "sqlite":
            index.close()


@pytest.mark.parametrize("kind", ["sqlite", "postgres", "neo4j"])
def test_rereview5_cursor_stays_small_with_many_notes(tmp_path, kind):
    from kognos import FirmBrainService
    vault = tmp_path / "vault"
    vault.mkdir()
    for i in range(1000):
        (vault / f"n{i}.md").write_text("---\nontology_class: Signal\ncollection: policies\nzones: [advisory]\nclassification: internal\napproval_status: approved\nrecorded_at: 2020-01-01\n---\nnote\n")
    index = _live_index(kind, tmp_path)
    try:
        index.sync_vault(vault)
        page = FirmBrainService(index).list_signals_since(_caller(), limit=50)
        assert len(page["next_cursor"]) < 200
    finally:
        if kind != "sqlite":
            index.close()


@pytest.mark.parametrize("kind", ["sqlite", "postgres", "neo4j"])
def test_rereview5_second_index_syncs_after_early_deprecation(tmp_path, kind):
    from kognos import FirmBrainService
    vault = tmp_path / "vault"
    vault.mkdir()
    first = _live_index(kind, tmp_path)
    (tmp_path / "other").mkdir()
    second = _live_index(kind, tmp_path / "other")
    caller = _caller(collections=["policies", "playbooks"])
    reviewer = _caller(caller_id="reviewer", collections=["policies", "playbooks"])
    try:
        first.sync_vault(vault)
        second.sync_vault(vault)
        service = FirmBrainService(first, gate=ALLOW)
        service.create_playbook_draft(caller, "guide", "Guide", "body", "1", "policies", ["advisory"])
        service.submit_playbook_for_review(caller, "guide", "1")
        published = service.publish_playbook(reviewer, "guide", "1")
        service.append_end_record(reviewer, vault, published["citation"]["note_id"], "2099-01-01", None, "later")
        second.sync_vault(vault)
        original = next((vault / ".kognos" / "end-records").glob("*.md")).read_text()
        service.deprecate_playbook(reviewer, "guide", "1", reason="early")
        assert original in [path.read_text() for path in (vault / ".kognos" / "end-records").glob("*.md")]
        second.sync_vault(vault)
        with pytest.raises(LookupError):
            FirmBrainService(second).get_playbook(caller, "guide")
        (vault / "new.md").write_text("---\ncollection: policies\nzones: [advisory]\nclassification: internal\napproval_status: approved\n---\nnew\n")
        second.sync_vault(vault)
        assert second.get_note("new") is not None
    finally:
        if kind != "sqlite":
            first.close()
            second.close()



@pytest.mark.parametrize('kind', ['sqlite', 'postgres', 'neo4j'])
@pytest.mark.parametrize('scenario', ['legacy', 'draft', 'as_of', 'collection'])
def test_rereview6_unread_note_events(tmp_path, kind, scenario):
    import base64
    import json
    from kognos import FirmBrainService
    vault = tmp_path / 'vault'
    vault.mkdir()
    def write(name, date, collection='policies', status='approved'):
        (vault / f'{name}.md').write_text(
            f'---\nontology_class: Signal\ncollection: {collection}\nzones: [advisory]\n'
            f'classification: internal\napproval_status: {status}\nrecorded_at: {date}\n---\nnote\n')
    write('a', '2023-01-01', 'other' if scenario == 'collection' else 'policies', 'draft' if scenario == 'draft' else 'approved')
    write('z', '2021-01-01')
    index = _live_index(kind, tmp_path)
    try:
        index.sync_vault(vault)
        service = FirmBrainService(index)
        caller = _caller()
        if scenario == 'legacy':
            old = service._legacy_signals_since(caller, limit=1)['signals'][0]
            cursor = base64.urlsafe_b64encode(json.dumps([old['timestamp'], old['note_id'], old['field']]).encode()).decode()
        else:
            first = service.list_signals_since(caller, as_of='2022-01-01' if scenario == 'as_of' else None)
            assert [s['note_id'] for s in first['signals']] == ['z']
            cursor = first['next_cursor']
            if scenario == 'draft':
                write('a', '2023-01-01')
                index.sync_vault(vault)
            if scenario == 'collection':
                caller = _caller(collections=['policies', 'other'])
        later = service.list_signals_since(caller, cursor)
        assert [s['note_id'] for s in later['signals']] == ['a']
    finally:
        index.close()


@pytest.mark.parametrize('kind', ['sqlite', 'postgres', 'neo4j'])
def test_rereview6_inaccessible_scheduled_signals_do_not_expand_cursor(tmp_path, kind):
    from datetime import datetime, timedelta, timezone
    from kognos import FirmBrainService
    index = _live_index(kind, tmp_path)
    try:
        service = FirmBrainService(index)
        future = (datetime.now(timezone.utc) + timedelta(days=1)).isoformat()
        other = _caller(collections=['other'])
        for i in range(100):
            service.emit_signal(other, 'future', {'i': i}, 'other', ['advisory'], occurred_at=future)
        page = service.list_signals_since(_caller())
        assert len(page['next_cursor']) < 200
    finally:
        index.close()


@pytest.mark.parametrize('kind', ['sqlite', 'postgres', 'neo4j'])
def test_rereview6_ordinary_signal_does_not_hide_closure(tmp_path, kind):
    from kognos import FirmBrainService
    from kognos.vault import write_end_record
    vault = tmp_path / 'vault'
    vault.mkdir()
    (vault / 'a.md').write_text('---\ncollection: policies\nzones: [advisory]\nclassification: internal\napproval_status: approved\nrecorded_at: 2020-01-01\n---\nnote\n')
    index = _live_index(kind, tmp_path)
    try:
        index.sync_vault(vault)
        service = FirmBrainService(index)
        service.emit_signal(_caller(), 'ordinary', {'note_id': 'a'}, 'policies', ['advisory'])
        write_end_record(vault, {'note_id': 'a', 'valid_to': '2023-01-01', 'recorded_until': '2023-01-01'})
        index.sync_vault(vault)
        assert 'ended' in [s['event_type'] for s in index.list_signals()]
    finally:
        index.close()


def test_rereview6_poll_during_sqlite_write(tmp_path):
    import sqlite3
    from kognos import FirmBrainService, SqliteIndex
    vault = tmp_path / 'vault'
    vault.mkdir()
    (vault / 's.md').write_text('---\nontology_class: Signal\ncollection: policies\nzones: [advisory]\nclassification: internal\napproval_status: approved\nrecorded_at: 2020-01-01\n---\nnote\n')
    path = tmp_path / 'index.db'
    index = SqliteIndex(path)
    try:
        index.sync_vault(vault)
        service = FirmBrainService(index)
        first = service.list_signals_since(_caller())
        writer = sqlite3.connect(path)
        try:
            writer.execute('BEGIN IMMEDIATE')
            index.conn.execute('PRAGMA busy_timeout=10')
            statements = []
            index.conn.set_trace_callback(statements.append)
            assert service.list_signals_since(_caller(), first['cursor'])['signals'] == []
            assert not any('INSERT' in statement.upper() for statement in statements)
        finally:
            index.conn.set_trace_callback(None)
            writer.rollback()
            writer.close()
    finally:
        index.close()


def test_rereview6_poll_reports_sqlite_write_failure(tmp_path):
    import sqlite3
    from kognos import FirmBrainService, SqliteIndex
    from kognos.vault import load_note
    vault = tmp_path / 'vault'
    vault.mkdir()
    path = vault / 's.md'
    path.write_text('---\nontology_class: Signal\ncollection: policies\nzones: [advisory]\nclassification: internal\napproval_status: approved\nrecorded_at: 2020-01-01\n---\nnote\n')
    db = tmp_path / 'index.db'
    index = SqliteIndex(db)
    try:
        writer = sqlite3.connect(db)
        try:
            writer.execute('BEGIN IMMEDIATE')
            index.conn.execute('PRAGMA busy_timeout=10')
            with pytest.raises(sqlite3.OperationalError):
                index.index_note(load_note(path, vault))
            statements = []
            index.conn.set_trace_callback(statements.append)
            assert FirmBrainService(index).list_signals_since(_caller())['signals'] == []
            assert not any('INSERT' in statement.upper() for statement in statements)
            index.conn.set_trace_callback(None)
        finally:
            writer.rollback()
            writer.close()
        index.index_note(load_note(path, vault))
        service = FirmBrainService(index)
        page = service.list_signals_since(_caller())
        assert len(page['signals']) == 1
        assert service.list_signals_since(_caller(), page['cursor'])['signals'] == []
    finally:
        index.close()


def test_rereview6_neo4j_invalid_expiry_does_not_hide_valid_notes(tmp_path):
    from kognos import CatalogFilter, FirmBrainService
    from kognos.adapters.neo4j import Neo4jIndexBackend
    from kognos.embeddings import HashEmbeddingProvider
    from kognos.vault import load_note
    from test_step4 import FakeNeo4jDriver
    vault = tmp_path / 'vault'
    vault.mkdir()
    for name in ('bad', 'good'):
        (vault / f'{name}.md').write_text('---\ncollection: policies\nzones: [advisory]\nclassification: internal\napproval_status: approved\n---\n# Hello\nhello\n')
    driver = FakeNeo4jDriver()
    index = Neo4jIndexBackend(driver=driver, embedder=HashEmbeddingProvider(2))
    for name in ('bad', 'good'):
        index.index_note(load_note(vault / f'{name}.md', vault), vectors=[1.0, 0.0])
    driver.notes['bad']['expires_at'] = '2026-02-30'
    driver.notes['good']['expires_at'] = '2099-01-01'
    driver.edges.append(('good', {'index_id': 'kognos_default', 'target': 'bad', 'link_type': 'related', 'classification': 'internal', 'anchor': '__preamble__'}))
    scope = CatalogFilter(collections=['policies'], zones=['advisory'], max_classification='internal')
    assert [n['note_id'] for n in index.filter_catalog(scope)] == ['good']
    assert {h.note_id for h in index.search_text('hello', scope)} == {'good'}
    assert {h.note_id for h in index.search_vector([1.0, 0.0], scope)} == {'good'}
    assert index.neighbours('good', filters=scope) == []
    assert {p['note_id'] for p in FirmBrainService(index).get_context_pack(_caller(), 'hello')['passages']} == {'good'}

@pytest.mark.parametrize('kind', ['sqlite', 'postgres', 'neo4j'])
def test_rereview6_widened_scope_recovers_durable_signals(tmp_path, kind):
    from kognos import FirmBrainService
    index = _live_index(kind, tmp_path)
    try:
        service = FirmBrainService(index)
        service.emit_signal(_caller(collections=['other']), 'update', {'value': 1}, 'other', ['advisory'])
        first = service.list_signals_since(_caller())
        assert first['signals'] == []
        later = service.list_signals_since(_caller(collections=['policies', 'other']), first['cursor'])
        assert [s['payload']['value'] for s in later['signals']] == [1]
        assert service.list_signals_since(_caller(collections=['policies', 'other']), later['cursor'])['signals'] == []
    finally:
        index.close()

@pytest.mark.parametrize('kind', ['sqlite', 'postgres', 'neo4j'])
@pytest.mark.parametrize('hidden', ['collection', 'draft'])
def test_rereview6_hidden_note_cursor_is_compact_and_recoverable(tmp_path, kind, hidden):
    from kognos import FirmBrainService
    vault = tmp_path / 'vault'
    vault.mkdir()
    collection = 'other' if hidden == 'collection' else 'policies'
    status = 'approved' if hidden == 'collection' else 'draft'
    for i in range(1000):
        (vault / f'n{i:04}.md').write_text(f'---\nontology_class: Signal\ncollection: {collection}\nzones: [advisory]\nclassification: internal\napproval_status: {status}\nrecorded_at: 2020-01-01\n---\nnote\n')
    index = _live_index(kind, tmp_path)
    try:
        index.sync_vault(vault)
        service = FirmBrainService(index)
        first = service.list_signals_since(_caller())
        assert first['signals'] == []
        assert len(first['cursor']) < 200
        from dataclasses import replace
        widened = replace(_caller(collections=['policies', 'other']), allow_drafts=True)
        later = service.list_signals_since(widened, first['cursor'], limit=1000)
        assert len(later['signals']) == 1000
    finally:
        index.close()


def test_rereview7_sqlite_poll_new_and_scheduled_events_query_only(tmp_path):
    from kognos import FirmBrainService, SqliteIndex
    from kognos.vault import load_note

    vault = tmp_path / 'vault'
    vault.mkdir()
    path = vault / 'signal.md'
    path.write_text('---\nontology_class: Signal\ncollection: policies\nzones: [advisory]\nclassification: internal\napproval_status: approved\nrecorded_at: 2020-01-01\nvalid_to: 2099-01-01\n---\nnote\n')
    index = SqliteIndex(tmp_path / 'db')
    try:
        index.index_note(load_note(path, vault))
        index.conn.execute('PRAGMA query_only=ON')
        service = FirmBrainService(index)
        first = service.list_signals_since(_caller())
        assert [item['field'] for item in first['signals']] == ['recorded_at']
        assert service.list_signals_since(_caller(), first['cursor'])['signals'] == []
    finally:
        index.close()


@pytest.mark.parametrize('kind', ['sqlite', 'postgres', 'neo4j'])
@pytest.mark.parametrize('changed', ['approval_status', 'collection', 'zones', 'classification'])
def test_rereview7_delivered_note_visibility_changes_are_events(tmp_path, kind, changed):
    from kognos import FirmBrainService
    vault = tmp_path / 'vault'
    vault.mkdir()
    path = vault / 'signal.md'
    values = dict(approval_status='approved', collection='policies', zones='[advisory]', classification='public')
    def write():
        path.write_text('---\nontology_class: Signal\nrecorded_at: 2020-01-01\n' +
                        ''.join(f'{key}: {value}\n' for key, value in values.items()) + '---\nnote\n')
    write()
    index = _live_index(kind, tmp_path)
    try:
        index.sync_vault(vault)
        service = FirmBrainService(index)
        caller = _caller(collections=['policies', 'other'], zones=['advisory', 'other'], allow_drafts=True)
        first = service.list_signals_since(caller)
        assert len(first['signals']) == 1
        values[changed] = dict(approval_status='draft', collection='other', zones='[other]', classification='internal')[changed]
        write()
        index.sync_vault(vault)
        second = service.list_signals_since(caller, first['cursor'])
        assert len(second['signals']) == 1
        assert second['signals'][0]['note_id'] == 'signal'
        assert service.list_signals_since(caller, second['cursor'])['signals'] == []
    finally:
        index.close()


def test_rereview7_alternating_scopes_keep_cursor_bounded(tmp_path):
    from kognos import FirmBrainService, SqliteIndex
    index = SqliteIndex(tmp_path / 'db')
    try:
        service = FirmBrainService(index)
        writer = _caller(collections=['policies', 'other'])
        for i in range(1000):
            collection = 'policies' if i % 2 == 0 else 'other'
            service.emit_signal(writer, 'update', {'value': i}, collection, ['advisory'])
        first = service.list_signals_since(_caller(), limit=1000)
        assert len(first['signals']) == 500
        assert len(first['cursor']) < 500
        wider = _caller(collections=['policies', 'other'])
        second = service.list_signals_since(wider, first['cursor'], limit=1000)
        assert {s['payload']['value'] for s in second['signals']} == set(range(1, 1000, 2))
        assert service.list_signals_since(wider, second['cursor'])['signals'] == []
    finally:
        index.close()


@pytest.mark.parametrize('kind', ['sqlite', 'postgres', 'neo4j'])
def test_rereview7_concurrent_pollers_see_visibility_change(tmp_path, kind):
    import os
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier
    from kognos import FirmBrainService, SqliteIndex
    vault = tmp_path / 'vault'
    vault.mkdir()
    path = vault / 'signal.md'
    def write(status):
        path.write_text(f'---\nontology_class: Signal\ncollection: policies\nzones: [advisory]\nclassification: internal\napproval_status: {status}\nrecorded_at: 2020-01-01\n---\nnote\n')
    write('approved')
    index = _live_index(kind, tmp_path)
    caller = _caller(allow_drafts=True)
    try:
        index.sync_vault(vault)
        cursor = FirmBrainService(index).list_signals_since(caller)['cursor']
        write('draft')
        index.sync_vault(vault)
        barrier = Barrier(3, timeout=30)
        def poll():
            if kind == 'sqlite':
                worker = SqliteIndex(tmp_path / 'db')
            elif kind == 'postgres':
                from kognos.adapters.postgres import PostgresAgeIndexBackend
                worker = PostgresAgeIndexBackend(dsn=os.environ['KOGNOS_TEST_POSTGRES_DSN'], graph_name=index.graph_name)
            else:
                from kognos.adapters.neo4j import Neo4jIndexBackend
                worker = Neo4jIndexBackend(uri=os.environ['KOGNOS_TEST_NEO4J_URI'], auth=(os.environ.get('KOGNOS_TEST_NEO4J_USER', 'neo4j'), os.environ.get('KOGNOS_TEST_NEO4J_PASSWORD', '')), index_id=index.index_id)
            try:
                barrier.wait()
                service = FirmBrainService(worker)
                page = service.list_signals_since(caller, cursor)
                assert len(page['signals']) == 1
                assert service.list_signals_since(caller, page['cursor'])['signals'] == []
            finally:
                worker.close()
        with ThreadPoolExecutor(max_workers=3) as pool:
            list(pool.map(lambda _: poll(), range(3)))
    finally:
        index.close()


def test_rereview7_postgres_read_only_transaction_and_timezones(tmp_path):
    import os
    reader_dsn = os.environ.get('KOGNOS_TEST_POSTGRES_READER_DSN')
    if not reader_dsn:
        pytest.skip('KOGNOS_TEST_POSTGRES_READER_DSN is not set')
    psycopg = pytest.importorskip('psycopg')
    from kognos import FirmBrainService
    from kognos.adapters.postgres import PostgresAgeIndexBackend
    from kognos.vault import load_note
    vault = tmp_path / 'vault'
    vault.mkdir()
    path = vault / 'signal.md'
    path.write_text('---\nontology_class: Signal\ncollection: policies\nzones: [advisory]\nclassification: internal\napproval_status: approved\nrecorded_at: 2020-01-01T00:00:00+00:00\n---\nnote\n')
    index = _live_index('postgres', tmp_path)
    try:
        index.index_note(load_note(path, vault))
        with psycopg.connect(reader_dsn) as conn:
            conn.execute('BEGIN READ ONLY')
            conn.execute("SET LOCAL TIME ZONE 'Asia/Singapore'")
            reader = PostgresAgeIndexBackend(connection=conn, graph_name=index.graph_name)
            first = FirmBrainService(reader).list_signals_since(_caller())
            assert len(first['signals']) == 1
            conn.execute('SAVEPOINT still_open')
            with psycopg.connect(reader_dsn) as other_conn:
                other_conn.execute('BEGIN READ ONLY')
                other_conn.execute("SET LOCAL TIME ZONE 'America/New_York'")
                other_reader = PostgresAgeIndexBackend(connection=other_conn, graph_name=index.graph_name)
                assert FirmBrainService(other_reader).list_signals_since(_caller(), first['cursor'])['signals'] == []
                other_conn.rollback()
            conn.execute('ROLLBACK TO SAVEPOINT still_open')
            conn.rollback()
    finally:
        index.close()


def test_scope_changes_reapproval_and_visibility_are_delivered_once(tmp_path):
    from kognos import FirmBrainService, SqliteIndex
    from kognos.vault import load_note
    vault = tmp_path / 'vault'
    vault.mkdir()
    path = vault / 'signal.md'
    index = SqliteIndex(tmp_path / 'db')
    def write(collection, approval):
        path.write_text(f'---\nontology_class: Signal\ncollection: {collection}\nzones: [advisory]\nclassification: internal\napproval_status: {approval}\nrecorded_at: 2020-01-01\n---\nnote\n')
        index.index_note(load_note(path, vault))
    try:
        service = FirmBrainService(index)
        caller = _caller()
        write('policies', 'approved')
        first = service.list_signals_since(caller)
        assert len(first['signals']) == 1
        write('other', 'approved')
        hidden = service.list_signals_since(caller, first['cursor'])
        assert hidden['signals'] == []
        write('policies', 'draft')
        draft = service.list_signals_since(caller, hidden['cursor'])
        assert draft['signals'] == []
        write('policies', 'approved')
        approved = service.list_signals_since(caller, draft['cursor'])
        assert len(approved['signals']) == 1
        assert service.list_signals_since(caller, approved['cursor'])['signals'] == []
        wider = _caller(collections=['policies', 'other'])
        # The historical event in the other collection is eligible after access widens.
        recovered = service.list_signals_since(wider, approved['cursor'])
        assert len(recovered['signals']) == 1
        assert service.list_signals_since(wider, recovered['cursor'])['signals'] == []
    finally:
        index.close()


def test_alternating_note_scopes_have_compact_recoverable_cursor(tmp_path):
    from kognos import FirmBrainService, SqliteIndex
    from kognos.vault import load_note
    vault = tmp_path / 'vault'
    vault.mkdir()
    index = SqliteIndex(tmp_path / 'db')
    try:
        for i in range(300):
            collection = 'policies' if i % 2 == 0 else 'other'
            path = vault / f'{i}.md'
            path.write_text(f'---\nontology_class: Signal\ncollection: {collection}\nzones: [advisory]\nclassification: internal\napproval_status: approved\nrecorded_at: 2020-01-01\n---\nnote\n')
            index.index_note(load_note(path, vault))
        service = FirmBrainService(index)
        first = service.list_signals_since(_caller(), limit=300)
        assert len(first['signals']) == 150
        assert len(first['cursor']) < 500
        wider = _caller(collections=['policies', 'other'])
        second = service.list_signals_since(wider, first['cursor'], limit=300)
        assert {item['note_id'] for item in second['signals']} == {str(i) for i in range(1, 300, 2)}
        assert service.list_signals_since(wider, second['cursor'])['signals'] == []
    finally:
        index.close()


def test_alternating_due_and_current_signals_keep_cursor_bounded(tmp_path):
    from datetime import datetime, timedelta, timezone
    import time
    from kognos import FirmBrainService, SqliteIndex
    index = SqliteIndex(tmp_path / 'db')
    try:
        service = FirmBrainService(index)
        caller = _caller()
        # Far enough ahead that a slow machine finishes emitting before it is due.
        due_at = datetime.now(timezone.utc) + timedelta(seconds=5)
        due = due_at.isoformat()
        for i in range(500):
            service.emit_signal(caller, f"due{i}", {"i": i}, "policies", ["advisory"], occurred_at=due)
            service.emit_signal(caller, f"now{i}", {"i": i}, "policies", ["advisory"])
        first = service.list_signals_since(caller, limit=1000)
        assert len(first["signals"]) == 500
        assert len(first["cursor"]) < 1000
        time.sleep(max(0, (due_at - datetime.now(timezone.utc)).total_seconds()) + 0.2)
        seen = {item["event_type"] for item in first["signals"]}
        cursor = first["next_cursor"]
        for _ in range(20):
            page = service.list_signals_since(caller, cursor, limit=50)
            assert len(page["cursor"]) < 1000
            seen.update(item["event_type"] for item in page["signals"])
            cursor = page["next_cursor"]
            if not page["has_more"]:
                break
        assert seen == {f"due{i}" for i in range(500)} | {f"now{i}" for i in range(500)}
        assert service.list_signals_since(caller, cursor)["signals"] == []
    finally:
        index.close()
