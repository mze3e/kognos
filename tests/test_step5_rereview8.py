"""Regressions found in the eighth Step 5 re-review."""
import os
import threading

import pytest

from test_step5_opus_fixes import _caller, _live_index
from test_step5_rereview7 import _note, _postgres


def test_postgres_autocommit_writer_holds_the_feed_lock(tmp_path):
    index = _live_index('postgres', tmp_path)
    import psycopg
    from kognos.adapters.postgres import PostgresAgeIndexBackend
    conn = psycopg.connect(os.environ['KOGNOS_TEST_POSTGRES_DSN'], autocommit=True)
    try:
        writer = PostgresAgeIndexBackend(connection=conn, graph_name=index.graph_name)
        execute, held = writer._execute, []
        def spy(sql, params=()):
            if sql.startswith('INSERT INTO kognos_signals'):
                held.append(execute("SELECT count(*) FROM pg_locks WHERE locktype = 'advisory' AND pid = pg_backend_pid()").fetchone()[0])
            return execute(sql, params)
        writer._execute = spy
        writer.emit_signal(_caller(), 'update', {}, 'policies', ['advisory'])
        assert held == [1]
        assert conn.info.transaction_status == psycopg.pq.TransactionStatus.IDLE
        assert len(index.list_signals()) == 1
    finally:
        conn.close()
        index.close()


def test_postgres_closure_sync_and_signal_note_do_not_deadlock(tmp_path):
    from kognos.vault import load_note, write_end_record
    vault = tmp_path / 'vault'
    vault.mkdir()
    _note(vault, 'closed')
    _note(vault, 'signal', ontology_class='Signal')
    syncer = _live_index('postgres', tmp_path)
    indexer = _postgres(syncer.graph_name)
    try:
        syncer.sync_vault(vault)
        write_end_record(vault, {'note_id': 'closed', 'valid_to': '2023-01-01', 'recorded_until': '2023-01-01'})
        recorded, waiting, errors = threading.Event(), threading.Event(), []
        emit, record = syncer._emit_closure_signal, indexer._record_note_events
        def slow_emit(*args):
            emit(*args)
            recorded.set()
            waiting.wait(1)
        def slow_record(note):
            waiting.set()
            record(note)
        syncer._emit_closure_signal, indexer._record_note_events = slow_emit, slow_record
        def run(action):
            try:
                action()
            except Exception as exc:
                errors.append(exc)
        first = threading.Thread(target=run, args=(lambda: syncer.sync_vault(vault),))
        first.start()
        assert recorded.wait(10)
        second = threading.Thread(target=run, args=(lambda: indexer.index_note(load_note(vault / 'signal.md', vault)),))
        second.start()
        first.join(20)
        second.join(20)
        assert errors == []
        assert 'ended' in [s['event_type'] for s in syncer.list_signals()]
    finally:
        indexer.close()
        syncer.close()


def test_neo4j_retries_when_rollback_also_fails():
    from kognos.adapters.neo4j import Neo4jIndexBackend

    class Deadlock(Exception):
        def is_retryable(self):
            return True

    class Driver:
        def session(self, database=None): return self
        def __enter__(self): return self
        def __exit__(self, *args): pass
        def begin_transaction(self): return self
        def commit(self): pass
        def rollback(self): raise RuntimeError('result failed')

    attempts = []
    def action():
        attempts.append(1)
        if len(attempts) == 1:
            raise Deadlock()
        return 'done'
    assert Neo4jIndexBackend(driver=Driver())._transaction(action) == 'done'
    assert len(attempts) == 2
