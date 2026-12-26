"""Failure and upgrade paths that must not lose or strand data."""
import base64
import json
import os
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

import pytest

from kognos import CatalogFilter, FirmBrainService, SqliteIndex
from kognos import vault
from kognos.service import NotFoundError
from kognos.vault import is_active_at, load_note, read_end_records, write_end_record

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
    root, index, service, reviewer = _in_review(kind, tmp_path)
    try:
        _fail_next_signal(monkeypatch, index, error)
        with pytest.raises(type(error)):
            service.publish_playbook(reviewer, "guide", "1")
        first = next((root / "playbooks").glob("*.md")).read_bytes()
        assert service.publish_playbook(reviewer, "guide", "1")["status"] == "published"
        assert service.get_playbook(reviewer, "guide")["body"] == "body"
        assert [p.read_bytes() for p in (root / "playbooks").glob("*.md")] == [first]
        assert service.deprecate_playbook(reviewer, "guide", "1")["status"] == "deprecated"
    finally:
        index.close()


@pytest.mark.parametrize("change", [
    ("\nbody\n", "\nedited by hand\n"),
    ("---\nbody", "sections:\n  - anchor: __preamble__\n    classification: restricted\n---\nbody"),
    ("status: ", "owner: someone\nstatus: "),
])
def test_an_edited_file_at_the_playbook_path_is_left_alone(tmp_path, monkeypatch, change):
    root, index, service, reviewer = _in_review("sqlite", tmp_path)
    try:
        _fail_next_signal(monkeypatch, index, Crash())
        with pytest.raises(Crash):
            service.publish_playbook(reviewer, "guide", "1")
        path = next((root / "playbooks").glob("*.md"))
        edited = path.read_text().replace(*change)
        assert edited != path.read_text()
        path.write_text(edited)
        with pytest.raises(ValueError, match="different playbook file"):
            service.publish_playbook(reviewer, "guide", "1")
        assert path.read_text() == edited
    finally:
        index.close()


def test_a_publication_that_cannot_be_indexed_is_not_served_after_a_sync(tmp_path, monkeypatch):
    from kognos.service import NotFoundError
    root, index, service, reviewer = _in_review("sqlite", tmp_path)
    try:
        def down(_):
            raise RuntimeError("provider down")

        with monkeypatch.context() as broken:
            broken.setattr(index, "index_note", down)
            with pytest.raises(RuntimeError):
                service.publish_playbook(reviewer, "guide", "1")
        index.sync_vault(root)
        with pytest.raises(NotFoundError):
            service.get_playbook(reviewer, "guide")
        assert service.publish_playbook(reviewer, "guide", "1")["status"] == "published"
    finally:
        index.close()


def test_an_unindexed_publication_is_removed_even_if_the_store_is_down(tmp_path, monkeypatch):
    root, index, service, reviewer = _in_review("sqlite", tmp_path)
    try:
        def outage(note):
            def down(*args):
                raise RuntimeError("store down")

            monkeypatch.setattr(index, "list_signals", down)
            raise RuntimeError("index down")

        monkeypatch.setattr(index, "index_note", outage)
        with pytest.raises(RuntimeError, match="index down"):
            service.publish_playbook(reviewer, "guide", "1")
        assert list((root / "playbooks").glob("*.md")) == []
    finally:
        index.close()


@pytest.mark.parametrize("change", [
    ("approver: ", "approver: \"author\" #"),
    ("published_at: ", "published_at: \"3026-01-01\" #"),
])
def test_a_retry_takes_no_approval_details_it_cannot_confirm(tmp_path, monkeypatch, change):
    import re
    root, index, service, reviewer = _in_review("sqlite", tmp_path)
    try:
        _fail_next_signal(monkeypatch, index, Crash())
        with pytest.raises(Crash):
            service.publish_playbook(reviewer, "guide", "1")
        path = next((root / "playbooks").glob("*.md"))
        key = change[0]
        value = "\"author\"" if key.startswith("approver") else "\"3026-01-01T00:00:00+00:00\""
        path.write_text(re.sub(f"(?m)^{key}.*$", key + value, path.read_text()))
        with pytest.raises(ValueError, match="different playbook file"):
            service.publish_playbook(reviewer, "guide", "1")
        assert service._playbooks()[("guide", "1")]["status"] == "review"
    finally:
        index.close()


def test_closure_waits_when_the_lock_also_blocks_reads(tmp_path, monkeypatch):
    import sqlite3
    root = tmp_path / "vault"
    root.mkdir()
    _note(root, "a", "2020-01-01T00:00:00+00:00")
    index = SqliteIndex(tmp_path / "db")
    try:
        index.sync_vault(root)
        record, read, locked = index.record_end_record, index.get_end_record, {"writes": 1, "reads": 0}

        def busy():
            raise sqlite3.OperationalError("database is locked")

        def write(*args):
            if locked["writes"]:
                locked["writes"], locked["reads"] = 0, 1
                busy()
            return record(*args)

        def get(note_id):
            if locked["reads"]:
                locked["reads"] = 0
                busy()
            return read(note_id)

        monkeypatch.setattr(index, "record_end_record", write)
        monkeypatch.setattr(index, "get_end_record", get)
        event = FirmBrainService(index, gate=ALLOW).append_end_record(_caller(), root, "a")
        assert read("a") == event
    finally:
        index.close()


@pytest.mark.parametrize("kind", BACKENDS)
def test_a_failure_after_a_sync_imported_the_closure_keeps_it(tmp_path, monkeypatch, kind):
    root = tmp_path / "vault"
    root.mkdir()
    _note(root, "a", "2020-01-01T00:00:00+00:00")
    index = _live_index(kind, tmp_path)
    try:
        index.sync_vault(root)
        import kognos.vault
        publish = kognos.vault.publish_file

        def fails_after_sync(temporary, path):
            if path.name != "a2.md":
                return publish(temporary, path)
            index.sync_vault(root)
            raise OSError("disk full")

        monkeypatch.setattr(kognos.vault, "publish_file", fails_after_sync)
        with pytest.raises(OSError):
            FirmBrainService(index, gate=ALLOW).append_end_record(
                _caller(), root, "a", supersedes_payload={"note_id": "a2", "body": "new"})
        assert [e["note_id"] for e in read_end_records(root)] == ["a"]
        index.sync_vault(root)
        assert index.get_end_record("a")
    finally:
        index.close()


@pytest.mark.parametrize("fails", [False, True])
def test_writes_without_hard_links_are_whole_or_absent(tmp_path, monkeypatch, fails):
    import os
    from kognos.vault import write_new_file

    def no_links(*_):
        raise OSError("no hard links")

    monkeypatch.setattr(os, "link", no_links)
    target = tmp_path / "note.md"
    if fails:
        def stopped(*_):
            assert not target.exists()
            raise OSError("stopped")

        with monkeypatch.context() as broken:
            broken.setattr(os, "replace", stopped)
            with pytest.raises(OSError, match="stopped"):
                write_new_file(target, "whole")
        assert list(tmp_path.iterdir()) == []
    write_new_file(target, "whole")
    with pytest.raises(FileExistsError):
        write_new_file(target, "other")
    assert [p.name for p in tmp_path.iterdir()] == ["note.md"] and target.read_text() == "whole"


def test_the_lock_is_released_while_a_forked_child_lives(tmp_path):
    import os
    import threading
    from kognos.vault import file_lock
    if not hasattr(os, "fork"):
        pytest.skip("needs fork")
    wait, done = os.pipe()
    try:
        with file_lock(tmp_path / "lock"):
            child = os.fork()
            if not child:
                os.read(wait, 1)  # Keeps the inherited descriptor open.
                os._exit(0)
        taken = threading.Event()

        def take():
            with file_lock(tmp_path / "lock"):
                taken.set()

        threading.Thread(target=take, daemon=True).start()
        assert taken.wait(5)
    finally:
        os.write(done, b"x")
        os.waitpid(child, 0)
        os.close(wait)
        os.close(done)


def test_an_existing_lock_file_needs_no_write_access(tmp_path, monkeypatch):
    from kognos import vault
    if not vault.fcntl:
        pytest.skip("Windows locks need write access")
    lock = tmp_path / "lock"
    lock.write_bytes(b"")
    original = Path.open

    def owned_by_another_user(self, mode="r", *args, **kwargs):
        if self == lock and mode not in ("rb", "xb"):
            raise PermissionError(str(self))
        return original(self, mode, *args, **kwargs)

    monkeypatch.setattr(Path, "open", owned_by_another_user)
    with vault.file_lock(lock):
        pass


def test_publishers_of_one_playbook_take_turns(tmp_path, monkeypatch):
    import threading
    root, index, service, reviewer = _in_review("sqlite", tmp_path)
    index.close()
    paused, resume, results = threading.Event(), threading.Event(), {}

    def publish(name, pause):
        own = SqliteIndex(tmp_path / "db")
        try:
            publisher = FirmBrainService(own, gate=ALLOW)
            record = own.record_signal

            def slow(*args):
                if pause:
                    paused.set()
                    resume.wait(10)
                return record(*args)

            own.record_signal = slow
            results[name] = publisher.publish_playbook(reviewer, "guide", "1")["status"]
        except ValueError as exc:
            results[name] = str(exc)
        finally:
            own.close()

    first = threading.Thread(target=publish, args=("first", True))
    second = threading.Thread(target=publish, args=("second", False))
    first.start()
    assert paused.wait(10)
    second.start()
    second.join(0.5)
    assert second.is_alive()  # Waiting for the first to record its publication.
    resume.set()
    first.join(10)
    second.join(10)
    assert results == {"first": "published", "second": "Invalid playbook transition"}


@pytest.mark.parametrize("unreadable", [False, True])
def test_a_closure_of_unknown_outcome_keeps_its_ledger_entry(tmp_path, monkeypatch, unreadable):
    import sqlite3
    root = tmp_path / "vault"
    root.mkdir()
    _note(root, "a", "2020-01-01T00:00:00+00:00")
    index = SqliteIndex(tmp_path / "db")
    try:
        index.sync_vault(root)
        read = index.get_end_record

        def fail(*args):
            if unreadable:
                def lost(_):
                    raise RuntimeError("connection lost")

                monkeypatch.setattr(index, "get_end_record", lost)
                raise RuntimeError("connection lost")
            raise sqlite3.OperationalError("database is locked")

        monkeypatch.setattr(index, "record_end_record", fail)
        with pytest.raises((RuntimeError, sqlite3.OperationalError)):
            FirmBrainService(index, gate=ALLOW).append_end_record(_caller(), root, "a")
        assert [e["note_id"] for e in read_end_records(root)] == ["a"]
        monkeypatch.setattr(index, "get_end_record", read)
        index.sync_vault(root)
        assert read("a")
    finally:
        index.close()


def test_a_draft_does_not_hide_a_playbook_published_in_the_vault(tmp_path):
    root = tmp_path / "vault"
    root.mkdir()
    (root / "guide.md").write_text(
        "---\nplaybook_key: guide\nversion: 1\npublished_at: 2020-01-01\ncollection: policies\n"
        "zones: [advisory]\nclassification: internal\napproval_status: approved\n---\nlive\n"
    )
    index = SqliteIndex(tmp_path / "db")
    try:
        index.sync_vault(root)
        service = FirmBrainService(index, gate=ALLOW)
        author = _caller(collections=["policies", "playbooks"])
        service.create_playbook_draft(author, "guide", "Guide", "draft", "1", "policies", ["advisory"])
        assert service.get_playbook(author, "guide")["body"] == "live"
    finally:
        index.close()


@pytest.mark.parametrize("kind", BACKENDS)
def test_a_late_publisher_cannot_revive_a_deprecated_playbook(tmp_path, monkeypatch, kind):
    root, index, service, reviewer = _in_review(kind, tmp_path)
    try:
        original = service._playbook_gate

        def paused(caller, action, item):
            monkeypatch.setattr(service, "_playbook_gate", original)
            service.publish_playbook(reviewer, "guide", "1")
            service.deprecate_playbook(reviewer, "guide", "1")
            return original(caller, action, item)

        monkeypatch.setattr(service, "_playbook_gate", paused)
        with pytest.raises(ValueError):
            service.publish_playbook(reviewer, "guide", "1")
        assert service._playbooks()[("guide", "1")]["status"] == "deprecated"
    finally:
        index.close()


@pytest.mark.parametrize("kind", BACKENDS)
def test_supersede_that_cannot_write_its_replacement_closes_nothing(tmp_path, monkeypatch, kind):
    import os
    root = tmp_path / "vault"
    root.mkdir()
    _note(root, "a", "2020-01-01T00:00:00+00:00")
    index = _live_index(kind, tmp_path)
    try:
        index.sync_vault(root)

        def full(_):
            raise OSError("disk full")

        monkeypatch.setattr(os, "fsync", full)
        with pytest.raises(OSError):
            FirmBrainService(index, gate=ALLOW).append_end_record(
                _caller(), root, "a", supersedes_payload={"note_id": "a2", "body": "new"})
        assert read_end_records(root) == [] and index.get_end_record("a") is None
        assert sorted(p.name for p in root.iterdir() if p.is_file()) == ["a.md"]
    finally:
        index.close()


def test_closure_waits_for_a_sync_holding_the_lock(tmp_path, monkeypatch):
    import sqlite3
    root = tmp_path / "vault"
    root.mkdir()
    _note(root, "a", "2020-01-01T00:00:00+00:00")
    index = SqliteIndex(tmp_path / "db")
    try:
        index.sync_vault(root)
        original, calls = index.record_end_record, []

        def locked_twice(*args, **kwargs):
            calls.append(1)
            if len(calls) < 3:
                raise sqlite3.OperationalError("database is locked")
            return original(*args, **kwargs)

        monkeypatch.setattr(index, "record_end_record", locked_twice)
        event = FirmBrainService(index, gate=ALLOW).append_end_record(_caller(), root, "a")
        assert index.get_end_record("a") == event and len(calls) == 3
    finally:
        index.close()


def test_concurrent_openers_complete_events_once(tmp_path):
    from concurrent.futures import ThreadPoolExecutor
    _old_database(tmp_path)
    with ThreadPoolExecutor(max_workers=4) as pool:
        for _ in range(10):
            index = SqliteIndex(tmp_path / "db")
            index.conn.execute("DELETE FROM metadata WHERE key='note_events_complete'")
            index.conn.commit()
            index.close()
            list(pool.map(lambda _: SqliteIndex(tmp_path / "db").close(), range(4)))
    index = SqliteIndex(tmp_path / "db")
    try:
        events = [(e["note_id"], e["field"], e["timestamp"]) for e in index.list_note_events()]
        assert len(events) == len(set(events)) == 3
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


@pytest.mark.parametrize("kind", BACKENDS)
@pytest.mark.parametrize("operation", ["sync_vault", "rebuild_from_vault"])
def test_a_closure_recorded_while_the_ledger_is_read_stays_closed(tmp_path, monkeypatch, kind, operation):
    root = tmp_path / "vault"
    root.mkdir()
    _note(root, "a", "2020-01-01T00:00:00+00:00")
    index = _live_index(kind, tmp_path)
    try:
        index.sync_vault(root)
        service = FirmBrainService(index, gate=ALLOW)
        original = index._validated_ledger

        def read_then_close(*args, **kwargs):
            monkeypatch.setattr(index, "_validated_ledger", original)
            records = original(*args, **kwargs)
            service.append_end_record(_caller(), root, "a")
            return records

        monkeypatch.setattr(index, "_validated_ledger", read_then_close)
        getattr(index, operation)(root)
        assert index.get_end_record("a")
    finally:
        index.close()


@pytest.mark.parametrize("kind", BACKENDS)
def test_an_early_closure_of_a_planned_one_is_announced(tmp_path, kind):
    root, index, service, reviewer = _in_review(kind, tmp_path)
    try:
        item = service.publish_playbook(reviewer, "guide", "1")
        note_id = item["citation"]["note_id"]
        service.append_end_record(_caller(collections=["policies", "playbooks"]), root, note_id,
                                  valid_to="2099-01-01T00:00:00+00:00", recorded_until="2099-01-01T00:00:00+00:00")

        def closures():
            return [s["payload"]["valid_to"][:4] for s in index.list_signals(0, 1000) if s["event_type"] == "ended"]

        assert closures() == ["2099"]
        service.deprecate_playbook(reviewer, "guide", "1")
        assert len(closures()) == 2 and closures()[1] != "2099"
        index.sync_vault(root)
        index.sync_vault(root)
        assert len(closures()) == 2
    finally:
        index.close()


def test_the_closure_time_is_taken_after_the_gate(tmp_path):
    from datetime import datetime, timezone
    root = tmp_path / "vault"
    root.mkdir()
    _note(root, "a", "2020-01-01T00:00:00+00:00")
    index = SqliteIndex(tmp_path / "db")
    try:
        index.sync_vault(root)
        returned = []

        def slow(**kwargs):
            returned.append(datetime.now(timezone.utc))
            return ALLOW(**kwargs)

        event = FirmBrainService(index, gate=slow).append_end_record(_caller(), root, "a")
        assert datetime.fromisoformat(event["recorded_until"]) >= returned[0]
    finally:
        index.close()


def test_a_proposal_whose_completion_failed_can_be_finished(tmp_path, monkeypatch):
    from kognos.vault import load_note
    root = tmp_path / "vault"
    root.mkdir()
    index = SqliteIndex(tmp_path / "db")
    try:
        index.sync_vault(root)
        service = FirmBrainService(index, gate=ALLOW)
        text = ("---\ncollection: policies\nzones: [advisory]\nclassification: internal\n"
                "approval_status: approved\nexpires_at: 2099-01-01\n---\nhello\n")
        note = load_note(root / "new.md", root, data=text.encode())
        proposal = service.propose(_caller(), "working", {"note_id": "new", "content_hash": note.content_hash,
                                                          "run_id": "r", "expires_at": "2099-01-01"})["proposalId"]

        def down(_):
            raise RuntimeError("store down")

        with monkeypatch.context() as broken:
            broken.setattr(index, "mark_proposal_applied", down)
            with pytest.raises(RuntimeError):
                service.apply_proposal(_caller(), proposal, note)
        assert service.apply_proposal(_caller(), proposal, note)["proposalId"] == proposal
        with pytest.raises(PermissionError):
            service.apply_proposal(_caller(), proposal, note)
        other = load_note(root / "new.md", root, data=(text + "changed\n").encode())
        with pytest.raises(ValueError, match="cannot be overwritten"):
            service.apply_writeback(_caller(), "working", other)
    finally:
        index.close()


@pytest.mark.parametrize("bits", ["AQ==!!!!", "AQ ==", "#AQ=="])
def test_a_cursor_bitmap_with_stray_characters_is_rejected(bits):
    from kognos.service import _validate_ranges
    with pytest.raises(ValueError, match="Invalid cursor"):
        _validate_ranges({"lo": 0, "bits": bits}, 10)


class _Embedder:
    dimensions = 2

    def __init__(self, model):
        self.model_name, self.down, self.calls = model, set(), []

    def embed_texts(self, texts):
        self.calls.extend(texts)
        if any(word in text for word in self.down for text in texts):
            raise RuntimeError("provider down")
        return [[1.0, 0.0] for _ in texts]


@pytest.mark.parametrize("previous", ["old", None])
def test_notes_stay_indexed_when_the_provider_is_down_during_a_re_embed(tmp_path, previous):
    root = tmp_path / "vault"
    root.mkdir()
    for name in ("a", "b"):
        _note(root, name, "2020-01-01T00:00:00+00:00")
    text = (root / "a.md").read_text()
    (root / "a.md").write_text(text + "\nalpha\n")
    first = SqliteIndex(tmp_path / "db", embedding_provider=_Embedder(previous) if previous else None,
                        remote_max_classification="restricted")
    first.sync_vault(root)
    first.close()
    provider = _Embedder("new")
    provider.down = {"alpha"}
    index = SqliteIndex(tmp_path / "db", embedding_provider=provider, remote_max_classification="restricted")
    vectors = lambda: sorted(row[0] for row in index.conn.execute("SELECT DISTINCT note_id FROM vectors"))
    try:
        summary = index.sync_vault(root)
        assert [item["path"] for item in summary["failed"]] == ["a.md"]
        assert index.get_note("a") and index.get_note("b") and vectors() == ["b"]
        provider.down, provider.calls = set(), []
        assert index.sync_vault(root)["failed"] == []
        assert vectors() == ["a", "b"] and provider.calls and all("alpha" in text for text in provider.calls)
    finally:
        index.close()


def _proposed(tmp_path):
    from kognos.vault import load_note
    root = tmp_path / "vault"
    root.mkdir()
    index = SqliteIndex(tmp_path / "db")
    index.sync_vault(root)
    service = FirmBrainService(index, gate=ALLOW)
    text = ("---\ncollection: policies\nzones: [advisory]\nclassification: internal\n"
            "approval_status: approved\nexpires_at: 2099-01-01\n---\nhello\n")
    note = load_note(root / "new.md", root, data=text.encode())

    def propose():
        return service.propose(_caller(), "working", {"note_id": "new", "content_hash": note.content_hash,
                                                      "run_id": "r", "expires_at": "2099-01-01"})["proposalId"]

    return root, index, service, note, propose


def _lose_acknowledgement(monkeypatch, index, service, proposal, note):
    original = index.index_note

    def committed_then_lost(item):
        original(item)
        raise ConnectionError("lost")

    with monkeypatch.context() as broken:
        broken.setattr(index, "index_note", committed_then_lost)
        with pytest.raises(ConnectionError):
            service.apply_proposal(_caller(), proposal, note)


def test_a_retry_writes_the_vault_file_it_reports(tmp_path, monkeypatch):
    root, index, service, note, propose = _proposed(tmp_path)
    try:
        proposal = propose()
        _lose_acknowledgement(monkeypatch, index, service, proposal, note)
        assert not (root / "new.md").exists()
        service.apply_proposal(_caller(), proposal, note)
        assert (root / "new.md").read_text() == note.raw_text
        index.sync_vault(root)
        assert index.get_note("new")
    finally:
        index.close()


def test_a_retry_refuses_a_file_changed_since(tmp_path, monkeypatch):
    root, index, service, note, propose = _proposed(tmp_path)
    try:
        proposal = propose()
        _lose_acknowledgement(monkeypatch, index, service, proposal, note)
        (root / "new.md").write_text(note.raw_text + "edited\n")
        with pytest.raises(ValueError, match="cannot be overwritten"):
            service.apply_proposal(_caller(), proposal, note)
        assert (root / "new.md").read_text().endswith("edited\n")
    finally:
        index.close()


def test_only_the_proposal_that_wrote_a_note_can_claim_it(tmp_path):
    root, index, service, note, propose = _proposed(tmp_path)
    try:
        first, second = propose(), propose()
        audit = service.apply_proposal(_caller(), first, note)
        rows = [row[0] for row in index.conn.execute("SELECT proposal_id FROM proposals")]
        for other in rows:
            if other != first:
                with pytest.raises((ValueError, PermissionError, LookupError)):
                    service.apply_proposal(_caller(), other, note)
        assert audit["proposalId"] == first and second in rows and "writing:" + first in rows
    finally:
        index.close()


@pytest.mark.parametrize("kind", BACKENDS)
@pytest.mark.parametrize("operation", ["sync_vault", "rebuild_from_vault"])
def test_a_replacement_written_while_the_vault_is_read_is_kept(tmp_path, monkeypatch, kind, operation):
    root = tmp_path / "vault"
    root.mkdir()
    _note(root, "a", "2020-01-01T00:00:00+00:00")
    index = _live_index(kind, tmp_path)
    try:
        index.sync_vault(root)
        service = FirmBrainService(index, gate=ALLOW)
        original = index._validated_ledger

        def read_then_supersede(*args, **kwargs):
            monkeypatch.setattr(index, "_validated_ledger", original)
            records = original(*args, **kwargs)
            _note(root, "b", "2020-01-01T00:00:00+00:00")
            return records

        monkeypatch.setattr(index, "_validated_ledger", read_then_supersede)
        getattr(index, operation)(root)
        assert index.get_note("b")
    finally:
        index.close()


@pytest.mark.parametrize("kind", BACKENDS)
def test_a_retried_early_closure_is_announced_once(tmp_path, monkeypatch, kind):
    root, index, service, reviewer = _in_review(kind, tmp_path)
    try:
        note_id = service.publish_playbook(reviewer, "guide", "1")["citation"]["note_id"]
        service.append_end_record(_caller(collections=["policies", "playbooks"]), root, note_id,
                                  valid_to="2099-01-01T00:00:00+00:00", recorded_until="2099-01-01T00:00:00+00:00")

        def fail(*args):
            raise RuntimeError("store down")

        with monkeypatch.context() as broken:
            broken.setattr(index, "replace_end_record", fail)
            with pytest.raises(RuntimeError):
                service.deprecate_playbook(reviewer, "guide", "1")
        service.deprecate_playbook(reviewer, "guide", "1")
        index.sync_vault(root)
        index.sync_vault(root)
        assert len([s for s in index.list_signals(0, 1000) if s["event_type"] == "ended"]) == 2
    finally:
        index.close()


@pytest.mark.parametrize("kind", BACKENDS)
def test_a_retried_first_closure_reaches_the_index(tmp_path, monkeypatch, kind):
    root, index, service, reviewer = _in_review(kind, tmp_path)
    try:
        note_id = service.publish_playbook(reviewer, "guide", "1")["citation"]["note_id"]

        def fail(*args):
            raise RuntimeError("store down")

        with monkeypatch.context() as broken:
            broken.setattr(index, "record_end_record", fail)
            with pytest.raises(RuntimeError):
                service.deprecate_playbook(reviewer, "guide", "1")
        assert not index.get_end_record(note_id)
        service.deprecate_playbook(reviewer, "guide", "1")
        assert index.get_end_record(note_id)
        assert len([s for s in index.list_signals(0, 1000) if s["event_type"] == "ended"]) == 1
    finally:
        index.close()


@pytest.mark.parametrize("kind", BACKENDS)
def test_a_ledger_rewritten_during_a_sync_does_not_replace_a_closure(tmp_path, monkeypatch, kind):
    root = tmp_path / "vault"
    root.mkdir()
    _note(root, "a", "2020-01-01T00:00:00+00:00")
    index = _live_index(kind, tmp_path)
    try:
        index.sync_vault(root)
        closed = FirmBrainService(index, gate=ALLOW).append_end_record(_caller(), root, "a")
        original = index._validated_ledger

        def check_then_rewrite(*args, **kwargs):
            monkeypatch.setattr(index, "_validated_ledger", original)
            records = original(*args, **kwargs)
            path, = (root / ".kognos" / "end-records").glob("*.md")
            path.write_text(json.dumps({**closed, "valid_to": "2099-01-01T00:00:00+00:00",
                                        "recorded_until": "2099-01-01T00:00:00+00:00"}))
            return records

        monkeypatch.setattr(index, "_validated_ledger", check_then_rewrite)
        with pytest.raises(ValueError):
            index.sync_vault(root)
        assert index.get_end_record("a") == closed
    finally:
        index.close()


def test_neo4j_search_and_traversal_skip_a_note_it_cannot_read(tmp_path):
    root = tmp_path / "vault"
    root.mkdir()
    _note(root, "a", "2020-01-01T00:00:00+00:00")
    _note(root, "b", "2020-01-01T00:00:00+00:00")
    (root / "a.md").write_text((root / "a.md").read_text() + "\nshared word related:: [[b]]\n")
    (root / "b.md").write_text((root / "b.md").read_text() + "\nshared word\n")
    index = _live_index("neo4j", tmp_path)
    try:
        index.sync_vault(root)
        scope = CatalogFilter(collections=["policies"], zones=["advisory"], max_classification="internal")
        assert sorted({h.note_id for h in index.search_text("shared", scope)}) == ["a", "b"]
        assert [h.note_id for h in index.neighbours("a", filters=scope)] == ["b"]
        index._run("MATCH (n:KognosNote {index_id: $index_id, note_id: 'b'}) SET n.raw_text = $raw",
                   {"raw": "---\nunclosed\n"})
        assert {h.note_id for h in index.search_text("shared", scope)} == {"a"}
        assert index.neighbours("a", filters=scope) == []
    finally:
        index.close()


def test_submitting_for_review_does_not_hand_out_the_draft_text(tmp_path):
    index = SqliteIndex(tmp_path / "db")
    try:
        (tmp_path / "vault").mkdir()
        index.sync_vault(tmp_path / "vault")
        service = FirmBrainService(index, gate=ALLOW)
        caller = _caller(collections=["policies", "playbooks"])
        assert not caller.allow_drafts
        service.create_playbook_draft(caller, "guide", "Guide", "secret draft", "1", "policies", ["advisory"], "internal")
        submitted = service.submit_playbook_for_review(caller, "guide", "1")
        assert sorted(submitted) == ["key", "status", "version"]
        published = service.publish_playbook(_caller(caller_id="reviewer", collections=["policies", "playbooks"]), "guide", "1")
        assert published["status"] == "published"
    finally:
        index.close()


@pytest.mark.parametrize("kind", BACKENDS)
def test_a_ledger_conflict_found_under_the_lock_is_reported(tmp_path, monkeypatch, kind):
    root = tmp_path / "vault"
    root.mkdir()
    _note(root, "a", "2020-01-01T00:00:00+00:00")
    index = _live_index(kind, tmp_path)
    try:
        index.sync_vault(root)
        closed = FirmBrainService(index, gate=ALLOW).append_end_record(_caller(), root, "a")
        original = index._validated_ledger

        def check_then_break(*args, **kwargs):
            monkeypatch.setattr(index, "_validated_ledger", original)
            records = original(*args, **kwargs)
            path, = (root / ".kognos" / "end-records").glob("*.md")
            path.write_text("not json")
            return records

        monkeypatch.setattr(index, "_validated_ledger", check_then_break)
        with pytest.raises(ValueError):
            index.sync_vault(root)
        assert index.get_end_record("a") == closed
        assert index.stats()["status"] != "ok"
    finally:
        index.close()


@pytest.mark.parametrize("kind", BACKENDS)
def test_a_deprecated_playbook_the_parser_rejects_is_not_served(tmp_path, monkeypatch, kind):
    root, index, service, reviewer = _in_review(kind, tmp_path)
    try:
        service.publish_playbook(reviewer, "guide", "1")
        service.deprecate_playbook(reviewer, "guide", "1")
        assert service.get_playbook(reviewer, "guide", include_deprecated=True)["body"]
        original = index.get_note
        monkeypatch.setattr(index, "get_note", lambda note_id: {**original(note_id), "raw_text": "---\nunclosed\n"})
        with pytest.raises(LookupError):
            service.get_playbook(reviewer, "guide", include_deprecated=True)
    finally:
        index.close()


@pytest.mark.parametrize("kind", BACKENDS)
def test_a_clean_sync_clears_a_conflict_reported_while_it_waited(tmp_path, monkeypatch, kind):
    root = tmp_path / "vault"
    root.mkdir()
    _note(root, "a", "2020-01-01T00:00:00+00:00")
    index = _live_index(kind, tmp_path)
    try:
        index.sync_vault(root)
        FirmBrainService(index, gate=ALLOW).append_end_record(_caller(), root, "a")
        original = index._validated_ledger
        ledger = root / ".kognos" / "end-records"
        (path,) = ledger.glob("*.md")
        good = path.read_text()

        def check_then_report(*args, **kwargs):
            monkeypatch.setattr(index, "_validated_ledger", original)
            records = original(*args, **kwargs)
            path.write_text("not json")
            with pytest.raises(ValueError):
                original(root)  # Another sync sees a damaged ledger.
            path.write_text(good)
            return records

        monkeypatch.setattr(index, "_validated_ledger", check_then_report)
        index.sync_vault(root)
        assert index.stats()["status"] == "ok"
    finally:
        index.close()


@pytest.mark.skipif("postgres" not in BACKENDS, reason="needs PostgreSQL")
@pytest.mark.parametrize("write", ["index_note", "remove_note"])
def test_a_note_write_waits_its_turn_behind_a_sync_or_rebuild(tmp_path, write):
    root = tmp_path / "vault"
    root.mkdir()
    _note(root, "a", "2020-01-01T00:00:00+00:00")
    index = _live_index("postgres", tmp_path)
    holder = type(index)(os.environ["KOGNOS_TEST_POSTGRES_DSN"], graph_name=index.graph_name)
    try:
        index.sync_vault(root)
        argument = load_note(root / "a.md", root) if write == "index_note" else "a"
        holder._lock_closures()  # A sync or rebuild in progress.
        done = threading.Event()
        worker = threading.Thread(target=lambda: (getattr(index, write)(argument), done.set()), daemon=True)
        worker.start()
        assert not done.wait(1)  # No row is written until the lock is free.
        holder._commit()
        assert done.wait(10)
    finally:
        holder.close()
        index.close()


SIGNAL = ("---\ncollection: policies\nzones: [advisory]\nclassification: internal\napproval_status: {}\n"
          "ontology_class: Signal\nrecorded_at: 2020-01-01T00:00:00+00:00\n---\nbody\n")


@pytest.mark.skipif("postgres" not in BACKENDS, reason="needs PostgreSQL")
def test_a_signal_note_removed_during_a_poll_does_not_break_it(tmp_path, monkeypatch):
    root = tmp_path / "vault"
    root.mkdir()
    for name in "ab":
        (root / f"{name}.md").write_text(SIGNAL.format("approved"))
    index = _live_index("postgres", tmp_path)
    other = type(index)(os.environ["KOGNOS_TEST_POSTGRES_DSN"], graph_name=index.graph_name)
    try:
        index.sync_vault(root)
        original = index.get_note

        def remove_then_read(note_id):
            monkeypatch.setattr(index, "get_note", original)
            other.remove_note("b")
            return original(note_id)

        monkeypatch.setattr(index, "get_note", remove_then_read)
        FirmBrainService(index, gate=ALLOW).list_signals_since(_caller())
    finally:
        other.close()
        index.close()


@pytest.mark.parametrize("kind", BACKENDS)
@pytest.mark.parametrize("limit", [1, 50])
def test_a_consumer_catching_up_gets_one_event_for_a_re_approved_note(tmp_path, kind, limit):
    root = tmp_path / "vault"
    root.mkdir()
    index = _live_index(kind, tmp_path)
    try:
        for status in ("approved", "withdrawn", "approved", "withdrawn", "approved"):
            (root / "a.md").write_text(SIGNAL.format(status))
            index.sync_vault(root)
        seen, _ = _drain_with(FirmBrainService(index, gate=ALLOW), limit)
        assert seen == ["a"]
    finally:
        index.close()


def _drain_with(service, limit):
    seen, cursor = [], None
    while True:
        page = service.list_signals_since(_caller(), cursor, limit=limit)
        seen += [s["note_id"] for s in page["signals"]]
        cursor = page["next_cursor"]
        if not page["has_more"]:
            return seen, cursor


@pytest.mark.parametrize("kind", BACKENDS)
def test_deprecating_over_an_unsynced_planned_closure_stops_serving(tmp_path, kind):
    root, index, service, reviewer = _in_review(kind, tmp_path)
    try:
        note_id = service.publish_playbook(reviewer, "guide", "1")["citation"]["note_id"]
        later = "2099-01-01T00:00:00+00:00"
        write_end_record(root, {"note_id": note_id, "valid_to": later, "recorded_until": later})
        service.deprecate_playbook(reviewer, "guide", "1")
        assert index.get_end_record(note_id)
        caller = _caller(collections=["policies", "playbooks"])
        assert not service.get_context_pack(caller, "research", query="body")["passages"]
    finally:
        index.close()


@pytest.mark.parametrize("kind", BACKENDS)
def test_deprecating_survives_a_sync_that_imports_the_planned_closure_meanwhile(tmp_path, monkeypatch, kind):
    root, index, service, reviewer = _in_review(kind, tmp_path)
    try:
        note_id = service.publish_playbook(reviewer, "guide", "1")["citation"]["note_id"]
        later = "2099-01-01T00:00:00+00:00"
        write_end_record(root, {"note_id": note_id, "valid_to": later, "recorded_until": later})
        original = vault.write_linked_end_record

        def sync_first(*args):
            index.sync_vault(root)  # Another caller's sync, before this closure is written.
            return original(*args)

        monkeypatch.setattr(vault, "write_linked_end_record", sync_first)
        service.deprecate_playbook(reviewer, "guide", "1")
        caller = _caller(collections=["policies", "playbooks"])
        assert not service.get_context_pack(caller, "research", query="body")["passages"]
    finally:
        index.close()


def test_a_late_submit_cannot_undo_a_deprecation(tmp_path):
    root = tmp_path / "vault"
    root.mkdir()
    index = SqliteIndex(tmp_path / "db")
    index.sync_vault(root)
    service = FirmBrainService(index, gate=ALLOW)
    scope = dict(collections=["policies", "playbooks"])
    author, reviewer = _caller(**scope), _caller(caller_id="rev", **scope)
    service.create_playbook_draft(author, "g", "t", "b", "1", "policies", ["advisory"], "internal")
    original, workers = index.record_signal, []

    def other():
        own = SqliteIndex(tmp_path / "db")
        late = FirmBrainService(own, gate=ALLOW)
        for step, caller in ((late.submit_playbook_for_review, author), (late.publish_playbook, reviewer),
                             (late.deprecate_playbook, reviewer)):
            try:
                step(caller, "g", "1")
            except ValueError:
                pass
        own.close()

    def record_while_another_caller_works(*args):
        index.record_signal = original
        workers.append(threading.Thread(target=other, daemon=True))
        workers[0].start()
        workers[0].join(2)  # It waits for this submit to finish.
        return original(*args)

    index.record_signal = record_while_another_caller_works
    service.submit_playbook_for_review(author, "g", "1")
    workers[0].join(20)
    assert service._playbooks()[("g", "1")]["status"] == "deprecated"
    index.close()


def test_underscore_joined_words_count_toward_the_search_term_cap():
    from kognos.index import MAX_SEARCH_TERMS, search_terms
    assert search_terms("client_review_guide") == ["client", "review", "guide"]
    assert len(search_terms("_".join(f"w{i}" for i in range(500)))) == MAX_SEARCH_TERMS


def test_applying_an_unknown_proposal_leaves_no_lock_file(tmp_path):
    root = tmp_path / "vault"
    root.mkdir()
    _note(root, "a", "2020-01-01T00:00:00+00:00")
    index = SqliteIndex(tmp_path / "db")
    index.sync_vault(root)
    with pytest.raises(NotFoundError):
        FirmBrainService(index, gate=ALLOW).apply_proposal(_caller(), "nope", load_note(root / "a.md", root))
    assert not list(root.glob(".kognos/locks/*"))
    index.close()


END_OF_2099 = "2099-01-01T00:00:00+00:00"


@pytest.mark.parametrize("kind", BACKENDS)
@pytest.mark.parametrize("then", ["deprecate", "sync", "rebuild", "upgrade"])
def test_a_past_date_query_keeps_the_end_date_known_then(tmp_path, kind, then):
    root, index, service, reviewer = _in_review(kind, tmp_path)
    try:
        note_id = service.publish_playbook(reviewer, "guide", "1")["citation"]["note_id"]
        caller = _caller(collections=["policies", "playbooks"])
        before = datetime.now(timezone.utc).isoformat()
        time.sleep(0.05)
        service.append_end_record(caller, root, note_id, valid_to=END_OF_2099)
        time.sleep(0.05)
        planned = datetime.now(timezone.utc).isoformat()
        time.sleep(0.05)
        service.deprecate_playbook(reviewer, "guide", "1")
        for _ in range(3):
            index.replace_end_record(index.get_end_record(note_id))
        if kind != "neo4j":
            closures = index.get_closures(note_id)
            assert len(closures) <= 3 and closures[1:] == [c for i, c in enumerate(closures[1:]) if c not in closures[1:1 + i]]
        if then == "upgrade":  # An index written before closure history was kept.
            index.sync_closure_history({})
            if kind != "neo4j":
                index._commit() if kind == "postgres" else index.conn.commit()
        if then in ("sync", "upgrade"):
            index.sync_vault(root)
        if then == "rebuild":
            index.rebuild_from_vault(root)

        def shown(known, true_on):
            filters = CatalogFilter(as_of_recorded=known, as_of_valid=true_on, approval_statuses=["approved"])
            return any(row["note_id"] == note_id for row in index.filter_catalog(filters))

        assert not shown(planned, "2100-01-01T00:00:00+00:00")  # Already known to end in 2099.
        assert shown(planned, "2098-01-01T00:00:00+00:00")  # The early deprecation was not yet known.
        assert shown(before, "2100-01-01T00:00:00+00:00")  # Nor was any end date before that.
        assert not shown(None, None)
    finally:
        index.close()


def test_a_vault_note_checked_at_a_past_date_keeps_the_end_date_known_then(tmp_path):
    root = tmp_path / "vault"
    root.mkdir()
    _note(root, "a", "2020-01-01T00:00:00+00:00")
    planned = {"note_id": "a", "valid_to": END_OF_2099, "recorded_until": "2021-01-01T00:00:00+00:00"}
    write_end_record(root, planned)
    vault.write_linked_end_record(root, {"note_id": "a", "valid_to": "2024-01-01T00:00:00+00:00",
                                         "recorded_until": "2024-01-01T00:00:00+00:00",
                                         "prior_recorded_until": planned["recorded_until"]})
    note = load_note(root / "a.md", root)
    assert not is_active_at(note, "2100-01-01T00:00:00+00:00", "2022-01-01T00:00:00+00:00")
    assert is_active_at(note, "2098-01-01T00:00:00+00:00", "2022-01-01T00:00:00+00:00")


@pytest.mark.skipif("postgres" not in BACKENDS, reason="needs PostgreSQL")
def test_a_replacement_during_a_past_date_read_cannot_hide_the_closure_it_replaced(tmp_path, monkeypatch):
    root, index, service, reviewer = _in_review("postgres", tmp_path)
    other = type(index)(os.environ["KOGNOS_TEST_POSTGRES_DSN"], graph_name=index.graph_name)
    try:
        note_id = service.publish_playbook(reviewer, "guide", "1")["citation"]["note_id"]
        service.append_end_record(_caller(collections=["policies", "playbooks"]), root, note_id, valid_to=END_OF_2099)
        time.sleep(0.05)
        planned = datetime.now(timezone.utc).isoformat()
        time.sleep(0.05)
        now = datetime.now(timezone.utc).isoformat()
        replacement = {**index.get_end_record(note_id), "valid_to": now, "recorded_until": now}
        original, replaced = index._execute, []

        def replace_between_reads(sql, params=()):
            result = original(sql, params)
            if "kognos_end_records" in sql and not replaced or "key LIKE" in sql and not replaced:
                replaced.append(True)
                other.replace_end_record(replacement)
            return result

        monkeypatch.setattr(index, "_execute", replace_between_reads)
        filters = CatalogFilter(as_of_recorded=planned, as_of_valid="2100-01-01T00:00:00+00:00", approval_statuses=["approved"])
        assert not any(row["note_id"] == note_id for row in index.filter_catalog(filters))
        assert replaced
    finally:
        other.close()
        index.close()


@pytest.mark.parametrize("kind", BACKENDS)
@pytest.mark.parametrize("failure", ["synced", "stopped"])
def test_a_supersede_that_never_wrote_its_replacement_can_be_retried(tmp_path, monkeypatch, kind, failure):
    root = tmp_path / "vault"
    root.mkdir()
    _note(root, "a", "2020-01-01T00:00:00+00:00")
    index = _live_index(kind, tmp_path)
    try:
        index.sync_vault(root)
        import kognos.vault
        publish = kognos.vault.publish_file
        service = FirmBrainService(index, gate=ALLOW)
        payload = {"note_id": "a2", "body": "new"}

        def fails(temporary, path):
            if path.name != "a2.md":
                return publish(temporary, path)
            if failure == "stopped":
                raise KeyboardInterrupt  # The process dies: nothing is rolled back.
            index.sync_vault(root)
            raise OSError("disk full")

        with monkeypatch.context() as broken:
            broken.setattr(kognos.vault, "publish_file", fails)
            with pytest.raises(KeyboardInterrupt if failure == "stopped" else OSError):
                service.append_end_record(_caller(), root, "a", supersedes_payload=payload)
        logged = read_end_records(root)
        failed_at = datetime.now(timezone.utc)

        other = _caller(caller_id="someone-else")
        for caller, kwargs in ((other, {"supersedes_payload": payload}),
                               (_caller(), {"supersedes_payload": {"note_id": "a3", "body": "new"}}),
                               (_caller(), {})):
            with pytest.raises(ValueError, match="already closed"):
                service.append_end_record(caller, root, "a", **kwargs)
        with pytest.raises(ValueError, match="keep the recorded valid_to"):
            service.append_end_record(_caller(), root, "a", valid_to="2099-01-01T00:00:00+00:00", supersedes_payload=payload)
        assert not (root / "a2.md").exists()

        result = service.append_end_record(_caller(), root, "a", supersedes_payload=payload)
        assert result["superseding_note_id"] == "a2" and result["retry_decision_id"]
        if kind == "sqlite":  # The retry's decision is kept with the other proposals.
            assert any("_kognita_decision" in row for row in index.conn.iterdump() if "proposals" in row)
        assert read_end_records(root) == logged and index.get_end_record("a")
        replacement = load_note(root / "a2.md", root)
        assert datetime.fromisoformat(str(replacement.front_matter.recorded_at).replace("Z", "+00:00")) >= failed_at
        assert index.get_note("a2")
        with pytest.raises(ValueError, match="already closed"):
            service.append_end_record(_caller(), root, "a", supersedes_payload=payload)
    finally:
        index.close()


@pytest.mark.parametrize("kind", BACKENDS)
@pytest.mark.parametrize("then", ["removed", "renamed"])
def test_a_written_replacement_that_was_later_taken_away_stays_away(tmp_path, kind, then):
    root = tmp_path / "vault"
    root.mkdir()
    _note(root, "a", "2020-01-01T00:00:00+00:00")
    index = _live_index(kind, tmp_path)
    try:
        index.sync_vault(root)
        service = FirmBrainService(index, gate=ALLOW)
        payload = {"note_id": "a2", "body": "new"}
        service.append_end_record(_caller(), root, "a", supersedes_payload=payload)
        if then == "removed":
            (root / "a2.md").unlink()
        else:
            (root / "a2.md").rename(root / "moved.md")
        index.sync_vault(root)
        with pytest.raises(ValueError, match="already closed"):
            service.append_end_record(_caller(), root, "a", supersedes_payload=payload)
        assert not (root / "a2.md").exists()
    finally:
        index.close()


@pytest.mark.parametrize("kind", BACKENDS)
def test_a_retry_waits_for_a_first_attempt_that_is_still_writing(tmp_path, monkeypatch, kind):
    root = tmp_path / "vault"
    root.mkdir()
    _note(root, "a", "2020-01-01T00:00:00+00:00")
    index = _live_index(kind, tmp_path)
    try:
        index.sync_vault(root)
        import kognos.vault
        publish = kognos.vault.publish_file
        payload = {"note_id": "a2", "body": "new"}
        first_thread, retries, outcome = threading.current_thread(), [], []

        def retry():
            if kind == "sqlite":
                other = _live_index(kind, tmp_path)  # The same database file.
            elif kind == "postgres":
                other = type(index)(dsn=os.environ["KOGNOS_TEST_POSTGRES_DSN"], graph_name=index.graph_name)
            else:
                auth = (os.environ.get("KOGNOS_TEST_NEO4J_USER", "neo4j"), os.environ.get("KOGNOS_TEST_NEO4J_PASSWORD", ""))
                other = type(index)(uri=os.environ["KOGNOS_TEST_NEO4J_URI"], auth=auth, index_id=index.index_id)
            try:
                FirmBrainService(other, gate=ALLOW).append_end_record(_caller(), root, "a", supersedes_payload=payload)
                outcome.append("written")
            except ValueError as exc:
                outcome.append(str(exc))
            finally:
                other.close()

        def fails_while_a_retry_arrives(temporary, path):
            if path.name != "a2.md" or threading.current_thread() is not first_thread:
                return publish(temporary, path)
            retries.append(threading.Thread(target=retry))
            retries[0].start()
            retries[0].join(1)
            assert retries[0].is_alive(), outcome  # It waits for this attempt to finish.
            raise OSError("disk full")

        monkeypatch.setattr(kognos.vault, "publish_file", fails_while_a_retry_arrives)
        with pytest.raises(OSError):
            FirmBrainService(index, gate=ALLOW).append_end_record(_caller(), root, "a", supersedes_payload=payload)
        retries[0].join(60)
        # The first attempt undid its closure, so the retry is a fresh supersede that keeps its own.
        assert outcome == ["written"]
        assert [e["note_id"] for e in read_end_records(root)] == ["a"]
        assert (root / "a2.md").exists() and index.get_end_record("a")
    finally:
        index.close()


@pytest.mark.parametrize("kind", BACKENDS)
@pytest.mark.parametrize("attempt", ["first", "retry"])
def test_a_replacement_written_just_before_the_process_stopped_stays_removed(tmp_path, monkeypatch, kind, attempt):
    root = tmp_path / "vault"
    root.mkdir()
    _note(root, "a", "2020-01-01T00:00:00+00:00")
    index = _live_index(kind, tmp_path)
    try:
        index.sync_vault(root)
        import kognos.vault
        publish = kognos.vault.publish_file
        service = FirmBrainService(index, gate=ALLOW)
        payload = {"note_id": "a2", "body": "new"}

        def stop(write):
            def stopped(temporary, path):
                if path.name != "a2.md":
                    return publish(temporary, path)
                if write:
                    publish(temporary, path)
                raise KeyboardInterrupt

            with monkeypatch.context() as broken:
                broken.setattr(kognos.vault, "publish_file", stopped)
                with pytest.raises(KeyboardInterrupt):
                    service.append_end_record(_caller(), root, "a", supersedes_payload=payload)

        if attempt == "retry":
            stop(write=False)
        stop(write=True)
        with pytest.raises(ValueError, match="run sync_vault"):
            service.append_end_record(_caller(), root, "a", supersedes_payload=payload)
        (root / "a2.md").unlink()
        index.sync_vault(root)
        with pytest.raises(ValueError, match="already closed"):
            service.append_end_record(_caller(), root, "a", supersedes_payload=payload)
        assert not (root / "a2.md").exists()
    finally:
        index.close()
