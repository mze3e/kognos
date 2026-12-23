"""Regressions found in the seventh Step 5 re-review."""
import os
import threading
from datetime import datetime, timedelta, timezone

import pytest

from kognos import CatalogFilter, FirmBrainService
from test_step5_opus_fixes import _caller, _live_index


def _postgres(graph):
    from kognos.adapters.postgres import PostgresAgeIndexBackend
    return PostgresAgeIndexBackend(dsn=os.environ['KOGNOS_TEST_POSTGRES_DSN'], graph_name=graph)


def _note(vault, name, **extra):
    fields = dict(collection='policies', zones='[advisory]', classification='internal', approval_status='approved', recorded_at='2020-01-01', **extra)
    (vault / f'{name}.md').write_text('---\n' + ''.join(f'{k}: {v}\n' for k, v in fields.items()) + '---\nhello\n')


def test_postgres_signal_committed_late_is_not_lost(tmp_path):
    slow = _live_index('postgres', tmp_path)
    fast, reader = _postgres(slow.graph_name), _postgres(slow.graph_name)
    try:
        inserted, release = threading.Event(), threading.Event()
        commit = slow._commit
        def late_commit():
            inserted.set()
            release.wait(10)
            commit()
        slow._commit = late_commit
        first = threading.Thread(target=slow.emit_signal, args=(_caller(), 'slow', {}, 'policies', ['advisory']))
        first.start()
        assert inserted.wait(10)
        second = threading.Thread(target=fast.emit_signal, args=(_caller(), 'fast', {}, 'policies', ['advisory']))
        second.start()
        second.join(1)
        service = FirmBrainService(reader)
        page = service.list_signals_since(_caller())
        reader.conn.rollback()
        release.set()
        first.join(10)
        second.join(10)
        later = service.list_signals_since(_caller(), page['cursor'])
        assert sorted(s['event_type'] for s in page['signals'] + later['signals']) == ['fast', 'slow']
    finally:
        for index in (slow, fast, reader):
            index.close()


def test_postgres_ensure_schema_does_not_wait_for_a_poller(tmp_path):
    index = _live_index('postgres', tmp_path)
    poller, starter = _postgres(index.graph_name), _postgres(index.graph_name)
    try:
        FirmBrainService(poller).list_signals_since(_caller())
        starter.conn.execute("SET lock_timeout = '2s'")
        starter.conn.commit()
        starter.ensure_schema()
    finally:
        for item in (poller, starter, index):
            item.close()


@pytest.mark.parametrize('kind', ['sqlite', 'postgres', 'neo4j'])
def test_note_with_future_expiry_is_readable(tmp_path, kind):
    vault = tmp_path / 'vault'
    vault.mkdir()
    _note(vault, 'memo', expires_at='2099-01-01')
    (vault / 'plain.md').write_text((vault / 'memo.md').read_text().replace('hello', 'hello related:: [[memo]]'))
    index = _live_index(kind, tmp_path)
    try:
        index.sync_vault(vault)
        scope = CatalogFilter(collections=['policies'], zones=['advisory'], max_classification='internal')
        assert [n['note_id'] for n in index.filter_catalog(scope)] == ['memo', 'plain']
        assert [n.note_id for n in index.neighbours('plain', filters=scope)] == ['memo']
        assert FirmBrainService(index).get_passage(_caller(), 'memo')['note_id'] == 'memo'
    finally:
        index.close()


def test_poll_encodes_deferred_ids_once_per_scope(tmp_path, monkeypatch):
    from kognos import service as module
    index = _live_index('sqlite', tmp_path)
    vault = tmp_path / 'vault'
    vault.mkdir()
    for i in range(50):
        _note(vault, f'n{i}', valid_to='2099-01-01')
    try:
        index.sync_vault(vault)
        service = FirmBrainService(index)
        future = (datetime.now(timezone.utc) + timedelta(days=1)).isoformat()
        for i in range(50):
            service.emit_signal(_caller(), 'later', {}, 'policies', ['advisory'], occurred_at=future)
        calls = []
        encode = module._ranges
        monkeypatch.setattr(module, '_ranges', lambda values: calls.append(1) or encode(values))
        first = service.list_signals_since(_caller(), limit=100)
        assert len(first['signals']) == 50
        assert service.list_signals_since(_caller(), first['cursor'])['signals'] == []
        assert len(calls) <= 6
    finally:
        index.close()


def test_neo4j_concurrent_signal_notes_do_not_fail(tmp_path):
    from concurrent.futures import ThreadPoolExecutor
    from kognos.adapters.neo4j import Neo4jIndexBackend
    from kognos.vault import load_note
    vault = tmp_path / 'vault'
    vault.mkdir()
    for i in range(160):
        _note(vault, f'n{i}', ontology_class='Signal')
    index = _live_index('neo4j', tmp_path)
    try:
        def write(worker):
            other = Neo4jIndexBackend(driver=index.driver, index_id=index.index_id)
            for i in range(worker, 160, 4):
                other.index_note(load_note(vault / f'n{i}.md', vault))
        with ThreadPoolExecutor(max_workers=4) as pool:
            list(pool.map(write, range(4)))
        assert len({event['seq'] for event in index.list_note_events()}) == 160
    finally:
        index.close()
