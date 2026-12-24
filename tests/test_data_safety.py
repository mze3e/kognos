"""Failure and upgrade paths that must not lose or strand data."""
import base64
import json
from pathlib import Path

import pytest

from kognos import FirmBrainService, SqliteIndex
from kognos.vault import read_end_records, write_end_record

from test_step5_opus_fixes import ALLOW, _caller, _live_index

BACKENDS = ["sqlite", "postgres", "neo4j"]


def _note(root, name, recorded_at):
    (root / f"{name}.md").write_text(
        "---\ncollection: policies\nzones: [advisory]\nclassification: internal\n"
        f"approval_status: approved\nrecorded_at: {recorded_at}\n---\nbody\n"
    )


def _drain(service, cursor):
    seen = []
    while True:
        page = service.list_signals_since(_caller(), cursor)
        seen += [s["note_id"] for s in page["signals"]]
        cursor = page["next_cursor"]
        if not page["has_more"]:
            return seen, cursor


def _old_database(tmp_path):
    """Three notes with no stored events, as version 0.1.0 left them."""
    root = tmp_path / "vault"
    root.mkdir()
    _note(root, "a", "2020-01-01T00:00:00+00:00")
    _note(root, "b", "2020-01-01T00:00:00+02:00")  # Later as text, earlier as an instant.
    _note(root, "c", "2021-01-01T00:00:00+00:00")
    index = SqliteIndex(tmp_path / "db")
    index.sync_vault(root)
    index.conn.execute("DELETE FROM note_events_v2")
    index.conn.execute("DELETE FROM metadata WHERE key='note_events_complete'")
    index.conn.commit()
    index.close()
    return root


@pytest.mark.parametrize("sync_first", [True, False])
def test_legacy_cursor_reads_exactly_the_unread_notes_after_upgrade(tmp_path, sync_first):
    root = _old_database(tmp_path)
    cursor = base64.urlsafe_b64encode(json.dumps(["2020-01-01T00:00:00+00:00", "a", "recorded_at"]).encode()).decode()
    index = SqliteIndex(tmp_path / "db")
    try:
        if sync_first:
            index.sync_vault(root)
        service = FirmBrainService(index)
        before, cursor = _drain(service, cursor)
        index.sync_vault(root)
        after, _ = _drain(service, cursor)
        assert (sorted(before), after) == (["b", "c"], [])
    finally:
        index.close()


def test_unscoped_events_are_scoped_before_a_cursor_reads_them(tmp_path):
    root = _old_database(tmp_path)
    index = SqliteIndex(tmp_path / "db")
    index.conn.execute("UPDATE note_events_v2 SET scope=NULL")
    index.conn.execute("DELETE FROM metadata WHERE key='note_events_complete'")
    index.conn.commit()
    index.close()
    index = SqliteIndex(tmp_path / "db")
    try:
        service = FirmBrainService(index)
        first, cursor = _drain(service, None)
        index.sync_vault(root)
        again, _ = _drain(service, cursor)
        assert (sorted(first), again) == (["a", "b", "c"], [])
    finally:
        index.close()


def test_failed_ledger_write_leaves_nothing_behind(tmp_path, monkeypatch):
    import os
    event = {"note_id": "a", "valid_to": "2020-01-01", "recorded_until": "2020-01-01"}

    def full(_):
        raise OSError("disk full")

    with monkeypatch.context() as broken:
        broken.setattr(os, "fsync", full)
        with pytest.raises(OSError):
            write_end_record(tmp_path, event)
    assert read_end_records(tmp_path) == []
    assert list((tmp_path / ".kognos" / "end-records").iterdir()) == []
    write_end_record(tmp_path, event)
    with pytest.raises(FileExistsError):
        write_end_record(tmp_path, {**event, "valid_to": "2021-01-01"})
    assert read_end_records(tmp_path)[0]["valid_to"] == "2020-01-01"


def _in_review(kind, tmp_path):
    root = tmp_path / "vault"
    root.mkdir()
    index = _live_index(kind, tmp_path)
    index.sync_vault(root)
    service = FirmBrainService(index, gate=ALLOW)
    author = _caller(collections=["policies", "playbooks"])
    reviewer = _caller(caller_id="reviewer", collections=["policies", "playbooks"])
    service.create_playbook_draft(author, "guide", "Guide", "body", "1", "policies", ["advisory"])
    service.submit_playbook_for_review(author, "guide", "1")
    return root, index, service, reviewer


def _fail_next_signal(monkeypatch, index, error):
    original = index.record_signal

    def once(*args, **kwargs):
        monkeypatch.setattr(index, "record_signal", original)
        raise error

    monkeypatch.setattr(index, "record_signal", once)


class Crash(BaseException):
    """Stands for a process that stops between the two writes."""


@pytest.mark.parametrize("kind", BACKENDS)
@pytest.mark.parametrize("error", [RuntimeError("signal store down"), Crash()])
def test_publication_recovers_when_the_workflow_write_is_lost(tmp_path, monkeypatch, kind, error):
    from kognos.service import NotFoundError
    root, index, service, reviewer = _in_review(kind, tmp_path)
    try:
        _fail_next_signal(monkeypatch, index, error)
        with pytest.raises(type(error)):
            service.publish_playbook(reviewer, "guide", "1")
        if isinstance(error, Exception):
            assert list((root / "playbooks").glob("*.md")) == []
        with pytest.raises(NotFoundError):
            service.get_playbook(reviewer, "guide")
        assert service.publish_playbook(reviewer, "guide", "1")["status"] == "published"
        assert service.get_playbook(reviewer, "guide")["body"] == "body"
        assert service.deprecate_playbook(reviewer, "guide", "1")["status"] == "deprecated"
    finally:
        index.close()


def test_a_different_file_at_the_playbook_path_is_left_alone(tmp_path, monkeypatch):
    root, index, service, reviewer = _in_review("sqlite", tmp_path)
    try:
        _fail_next_signal(monkeypatch, index, Crash())
        with pytest.raises(Crash):
            service.publish_playbook(reviewer, "guide", "1")
        path = next((root / "playbooks").glob("*.md"))
        path.write_text(path.read_text().replace("\nbody\n", "\nedited by hand\n"))
        with pytest.raises(ValueError, match="different playbook file"):
            service.publish_playbook(reviewer, "guide", "1")
        assert "edited by hand" in path.read_text()
    finally:
        index.close()


def _sync_first(monkeypatch, index, root):
    """Make a sync import the ledger entry just before the closure is recorded."""
    original = index.record_end_record

    def racing(*args, **kwargs):
        monkeypatch.setattr(index, "record_end_record", original)
        index.sync_vault(root)
        return original(*args, **kwargs)

    monkeypatch.setattr(index, "record_end_record", racing)


@pytest.mark.parametrize("kind", BACKENDS)
@pytest.mark.parametrize("replace", [False, True])
def test_closure_succeeds_when_a_sync_records_it_first(tmp_path, monkeypatch, kind, replace):
    root = tmp_path / "vault"
    root.mkdir()
    _note(root, "a", "2020-01-01T00:00:00+00:00")
    index = _live_index(kind, tmp_path)
    try:
        index.sync_vault(root)
        service = FirmBrainService(index, gate=ALLOW)
        _sync_first(monkeypatch, index, root)
        payload = {"note_id": "a2", "body": "new"} if replace else None
        event = service.append_end_record(_caller(), root, "a", supersedes_payload=payload)
        assert index.get_end_record("a") == event
        assert [e["note_id"] for e in read_end_records(root)] == ["a"]
        assert bool(index.get_note("a2")) is replace
        kinds = [s["event_type"] for s in index.list_signals(0, 100) if s["event_type"] in ("ended", "superseded")]
        assert kinds == ["superseded" if replace else "ended"]
    finally:
        index.close()


@pytest.mark.parametrize("kind", BACKENDS)
def test_deprecation_succeeds_when_a_sync_records_the_closure_first(tmp_path, monkeypatch, kind):
    root, index, service, reviewer = _in_review(kind, tmp_path)
    try:
        service.publish_playbook(reviewer, "guide", "1")
        _sync_first(monkeypatch, index, root)
        assert service.deprecate_playbook(reviewer, "guide", "1")["status"] == "deprecated"
    finally:
        index.close()
