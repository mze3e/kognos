"""Regressions found in the ninth Step 5 re-review."""
import base64
import json
import os
import threading
import time

import pytest

from kognos import FirmBrainService
from test_step5_opus_fixes import ALLOW, _caller, _live_index
from test_step5_rereview7 import _note, _postgres

BODY = '# Public\nopen text\n\n# Secret\nhidden text'


def _published(kind, tmp_path):
    vault = tmp_path / 'vault'
    vault.mkdir()
    index = _live_index(kind, tmp_path)
    index.sync_vault(vault)
    service = FirmBrainService(index, gate=ALLOW)
    service.create_playbook_draft(_caller(), 'guide', 'Guide', BODY, '1', 'policies', ['advisory'])
    service.submit_playbook_for_review(_caller(), 'guide', '1')
    service.publish_playbook(_caller(caller_id='reviewer'), 'guide', '1')
    return vault, index, service, next((vault / 'playbooks').glob('*.md'))


@pytest.mark.parametrize('kind', ['sqlite', 'postgres', 'neo4j'])
def test_playbook_text_follows_the_vault(tmp_path, kind):
    vault, index, service, path = _published(kind, tmp_path)
    try:
        original = path.read_text()
        assert 'hidden text' in service.get_playbook(_caller(), 'guide')['body']
        path.write_text(original.replace('status: "published"\n', 'status: "published"\nsections:\n  - anchor: secret\n    classification: restricted\n'))
        index.sync_vault(vault)
        body = service.get_playbook(_caller(), 'guide')['body']
        assert 'open text' in body and 'hidden text' not in body
        assert 'hidden text' in service.get_playbook(_caller(max_classification='restricted'), 'guide')['body']
        path.write_text(original.replace('hidden text', 'removed'))
        index.sync_vault(vault)
        page = service.get_playbook(_caller(), 'guide')
        assert 'hidden text' not in page['body']
        assert page['citation']['content_hash'] == index.get_note(page['citation']['note_id'])['content_hash']
        path.write_text(original.replace('status: "published"\n', 'status: "published"\nsections:\n  - anchor: secret\n    classification: restricted\n'))
        index.sync_vault(vault)
        assert 'hidden text' not in str(service.deprecate_playbook(_caller(caller_id='reviewer'), 'guide', '1'))
        assert 'hidden text' not in service.get_playbook(_caller(), 'guide', include_deprecated=True)['body']
    finally:
        index.close()


@pytest.mark.parametrize('kind', ['sqlite', 'postgres', 'neo4j'])
def test_signal_feed_does_not_carry_playbook_text(tmp_path, kind):
    vault, index, service, path = _published(kind, tmp_path)
    try:
        path.write_text(path.read_text().replace('classification: "internal"', 'classification: "restricted"'))
        index.sync_vault(vault)
        for cursor in (None, 0):
            for drafts in (False, True):
                page = service.list_signals_since(_caller(allow_drafts=drafts), cursor)
                assert any(s.get('event_type') == 'playbook_workflow' and s['payload']['key'] == 'guide' for s in page['signals'])
                assert 'hidden text' not in str(page)
    finally:
        index.close()


@pytest.mark.parametrize(('prefix', 'field', 'after'), [('v7:', 'pending', 'durable_after'), ('v7:', 'note_pending', 'note_after'), ('v2:', 'pending', 'after')])
def test_small_cursor_cannot_request_a_large_bitmap(tmp_path, monkeypatch, prefix, field, after):
    from kognos import service as module
    built = []
    pack = module._pack_bitmap
    def bounded(values, lo):
        built.append(max(values) - lo)
        assert built[-1] <= 8 * module._MAX_BITMAP_BYTES
        return pack(values, lo)
    monkeypatch.setattr(module, '_pack_bitmap', bounded)
    state = {after: 2**40, field: list(range(1, 64, 2)) + [2**40]}
    cursor = prefix + base64.urlsafe_b64encode(json.dumps(state).encode()).decode()
    page = FirmBrainService(_live_index('sqlite', tmp_path)).list_signals_since(_caller(), cursor)
    assert len(page['next_cursor']) < 2000


def test_encoder_never_exceeds_the_decoder_limit():
    from kognos.service import _MAX_BITMAP_BYTES, _in_ranges, _ranges, _validate_ranges
    values = list(range(1, 8 * _MAX_BITMAP_BYTES + 64, 3))
    encoded = _ranges(values)
    _validate_ranges(encoded, values[-1])
    assert _in_ranges(values[-1], encoded) and not _in_ranges(2, encoded)
    edge = list(range(1, 8 * _MAX_BITMAP_BYTES + 1, 3))
    _validate_ranges(_ranges(edge), edge[-1])


@pytest.mark.parametrize('action', ['sync_vault', 'rebuild_from_vault'])
def test_postgres_autocommit_batch_and_signal_note_do_not_deadlock(tmp_path, action):
    base = _live_index('postgres', tmp_path)
    import psycopg
    from kognos.adapters.postgres import PostgresAgeIndexBackend
    from kognos.vault import load_note
    vault, other = tmp_path / 'vault', tmp_path / 'other'
    vault.mkdir()
    other.mkdir()
    for name in ('a', 'b'):
        _note(vault, name, ontology_class='Signal')
    _note(other, 'z', ontology_class='Signal')
    base.sync_vault(vault)
    for name in ('a', 'b'):
        _note(vault, name, ontology_class='Signal', title='changed')
    conn = psycopg.connect(os.environ['KOGNOS_TEST_POSTGRES_DSN'], autocommit=True)
    batch = PostgresAgeIndexBackend(connection=conn, graph_name=base.graph_name)
    indexer = _postgres(base.graph_name)
    locked, resume, errors = threading.Event(), threading.Event(), []
    lock = batch._lock_feed
    def hold():
        lock()
        locked.set()
        resume.wait(10)
    batch._lock_feed = hold
    def run(call):
        try:
            call()
        except Exception as exc:
            errors.append(exc)
    try:
        first = threading.Thread(target=run, args=(lambda: getattr(batch, action)(vault),))
        first.start()
        assert locked.wait(10)
        second = threading.Thread(target=run, args=(lambda: indexer.index_note(load_note(other / 'z.md', other)),))
        second.start()
        pid, deadline = indexer.conn.info.backend_pid, time.monotonic() + 10
        while not base.conn.execute("SELECT 1 FROM pg_locks WHERE pid = %s AND NOT granted", (pid,)).fetchone():
            assert time.monotonic() < deadline, 'the indexer never waited for the batch'
            time.sleep(0.02)
        base.conn.rollback()
        resume.set()
        first.join(20)
        second.join(20)
        assert errors == []
        assert {n['note_id'] for n in base.list_signal_notes()} == {'a', 'b', 'z'}
        assert conn.info.transaction_status == psycopg.pq.TransactionStatus.IDLE
    finally:
        resume.set()
        indexer.close()
        conn.close()
        base.close()


def test_postgres_autocommit_reindex_failure_keeps_sections(tmp_path):
    base = _live_index('postgres', tmp_path)
    import psycopg
    from kognos.adapters.postgres import PostgresAgeIndexBackend
    from kognos.vault import load_note
    _note(tmp_path, 'a')
    note = load_note(tmp_path / 'a.md', tmp_path)
    base.index_note(note)
    conn = psycopg.connect(os.environ['KOGNOS_TEST_POSTGRES_DSN'], autocommit=True)
    try:
        writer = PostgresAgeIndexBackend(connection=conn, graph_name=base.graph_name)
        def fail(*args):
            raise RuntimeError('graph failed')
        writer._cypher = fail
        with pytest.raises(RuntimeError, match='graph failed'):
            writer.index_note(note)
        assert base.get_sections('a')
    finally:
        conn.close()
        base.close()


def test_postgres_interrupted_upgrade_still_drops_the_old_key():
    from kognos.adapters.postgres import PostgresAgeIndexBackend
    from test_step4 import FakePostgresConnection
    class Interrupted(FakePostgresConnection):
        def execute(self, sql, params=()):
            result = super().execute(sql, params)
            if sql.startswith('SELECT attname'):
                return self.db.execute("SELECT 'scope'")
            if sql.startswith('SELECT indexname'):
                return self.db.execute("SELECT 'kognos_note_events_pkey'")
            return result
    conn = Interrupted()
    PostgresAgeIndexBackend(connection=conn).ensure_schema()
    assert any('DROP CONSTRAINT IF EXISTS kognos_note_events_pkey' in sql for sql, _ in conn.calls)
