"""Opt-in conformance checks against configured database services."""
import json
import os
import uuid
from concurrent.futures import ThreadPoolExecutor

import pytest

from kognos.service import FirmBrainService
from kognos.vault import load_note, vault_paths


@pytest.fixture(params=['postgres', 'neo4j'])
def live_backend(request):
    kind = request.param
    env = 'KOGNOS_TEST_POSTGRES_DSN' if kind == 'postgres' else 'KOGNOS_TEST_NEO4J_URI'
    value = os.environ.get(env)
    if not value:
        pytest.skip(f'{env} is not set')
    namespace = 'test_' + uuid.uuid4().hex
    if kind == 'postgres':
        from kognos.adapters.postgres import PostgresAgeIndexBackend
        backend = PostgresAgeIndexBackend(dsn=value, graph_name=namespace)
        backend.ensure_schema()
        backend.conn.execute("SET TIME ZONE 'Asia/Singapore'")
        backend.conn.commit()
    else:
        from kognos.adapters.neo4j import Neo4jIndexBackend
        auth = (os.environ.get('KOGNOS_TEST_NEO4J_USER', 'neo4j'), os.environ.get('KOGNOS_TEST_NEO4J_PASSWORD', ''))
        backend = Neo4jIndexBackend(uri=value, auth=auth, index_id=namespace)
        backend.ensure_schema()
    yield backend
    backend.close()


def test_live_service_and_storage(live_backend, setup):
    vault, _, caller = setup
    (vault / 'signal.md').write_text('---\nontology_class: Signal\ncollection: policies\nzones: [advisory]\nclassification: internal\napproval_status: approved\nrecorded_at: 2020-01-01T08:00:00+08:00\n---\nhello\n')
    (vault / 'play.md').write_text('---\nplaybook_key: sample\npublished_at: 2020-01-01\ncollection: policies\nzones: [advisory]\nclassification: internal\napproval_status: approved\n---\nhello\n')
    for path in vault_paths(vault): live_backend.index_note(load_note(path, vault))
    assert live_backend.get_note('play')['valid_to'] is None
    from kognos.vault import _instant
    assert _instant(live_backend.get_note('signal')['recorded_at']).isoformat().startswith('2020-01-01T00:00:00')
    service = FirmBrainService(live_backend, gate=lambda **kw: {'outcome': 'ALLOW', 'decision_id': 'd', 'evidence_id': 'e'})
    responses = [service.whoami(caller), service.get_truth_map(caller), service.get_context_pack(caller, 'what about hello'), service.get_playbook(caller, 'sample'), service.resolve_source(caller, 'Policy'), service.get_passage(caller, 'a'), service.list_signals_since(caller), service.propose(caller, 'working', {'text': 'hello', 'run_id': 'live-run', 'expires_at': '2099-01-01'}), service.health(caller)]
    assert responses[2]['passages'] and responses[6]['signals']
    for response in responses: json.dumps(response)


def test_live_concurrent_writes(live_backend):
    # The Neo4j driver supports concurrent sessions; PostgreSQL needs independent connections.
    def write(i):
        if hasattr(live_backend, 'driver'):
            return live_backend.record_signal('test', {'i': i})
        from kognos.adapters.postgres import PostgresAgeIndexBackend
        other = PostgresAgeIndexBackend(dsn=os.environ['KOGNOS_TEST_POSTGRES_DSN'], graph_name=live_backend.graph_name)
        try: return other.record_signal('test', {'i': i})
        finally: other.close()
    with ThreadPoolExecutor(max_workers=4) as pool:
        ids = list(pool.map(write, range(8)))
    assert len(set(ids)) == 8
    assert len(live_backend.list_signals()) == 8


def test_live_closures_and_step4_regressions(live_backend, tmp_path):
    from kognos.models import CatalogFilter, CallerContext
    from kognos.vault import write_end_record
    vault = tmp_path / 'vault'
    vault.mkdir()
    (vault / 'a.md').write_text('---\ncollection: policies\nzones: [advisory]\nclassification: internal\napproval_status: approved\nvalid_from: 2020-01-01\nrecorded_at: 2020-01-01\nsource_ref: policy-1\n---\n# A\nhello related:: [[b]]\n')
    (vault / 'b.md').write_text('---\ncollection: policies\nzones: [advisory]\nclassification: internal\napproval_status: approved\n---\n# B\nworld\n')
    live_backend.sync_vault(vault)
    write_end_record(vault, {'note_id': 'a', 'valid_to': '2023-01-01', 'recorded_until': '2024-01-01'})
    live_backend.sync_vault(vault)
    assert live_backend.get_end_record('a')['valid_to'] == '2023-01-01'
    scope = CatalogFilter(collections=['policies'], zones=['advisory'], max_classification='internal')
    assert live_backend.filter_catalog(CatalogFilter(collections=['policies'], zones=['advisory'], max_classification='internal', as_of_valid='2022-12-31', as_of_recorded='2024-01-01'))
    assert not any(row['note_id'] == 'a' for row in live_backend.filter_catalog(CatalogFilter(collections=['policies'], zones=['advisory'], max_classification='internal', as_of_valid='2023-01-01', as_of_recorded='2024-01-01')))
    live_backend.get_sections('b')
    assert live_backend.neighbours('a', filters=scope) == []  # Closed today.
    before = CatalogFilter(collections=['policies'], zones=['advisory'], max_classification='internal', as_of_valid='2022-12-31', as_of_recorded='2023-12-31')
    hits = live_backend.neighbours('a', filters=before)
    assert [hit.note_id for hit in hits] == ['b']
    citation = hits[0].citations[0]
    for key in ('path', 'source_ref', 'approval_status', 'source_kind'):
        assert key in citation
    if hasattr(live_backend, 'conn'):
        from kognos.adapters.postgres import PostgresAgeIndexBackend
        other = PostgresAgeIndexBackend(dsn=__import__('os').environ['KOGNOS_TEST_POSTGRES_DSN'], graph_name=live_backend.graph_name)
        try:
            other.get_sections('b')
            assert [hit.note_id for hit in other.neighbours('a', filters=before)] == [hit.note_id for hit in hits]
        finally:
            other.close()
    if hasattr(live_backend, 'driver'):
        rebuilt = tmp_path / 'other'
        rebuilt.mkdir()
        live_backend.rebuild_from_vault(rebuilt)
        assert live_backend.get_vault_root() == str(rebuilt.resolve())
        live_backend.sync_vault(rebuilt)
    caller = CallerContext('agent', 'help', ['policies'], ['advisory'], 'internal')
    service = FirmBrainService(live_backend, gate=lambda **kw: {'outcome': 'ALLOW', 'decision_id': 'd', 'evidence_id': 'e'})
    if hasattr(live_backend, 'get_note') and live_backend.get_note('b'):
        service.propose(caller, 'working', {'text': 'hello', 'run_id': 'live-run', 'expires_at': '2099-01-01'})


def test_live_postgres_rollback_and_non_superuser(live_backend):
    if not hasattr(live_backend, 'conn'):
        pytest.skip('postgres only')
    import os
    from kognos.adapters.postgres import PostgresAgeIndexBackend
    reader = os.environ.get('KOGNOS_TEST_POSTGRES_READER_DSN')
    if not reader:
        pytest.skip('KOGNOS_TEST_POSTGRES_READER_DSN is not set')
    try:
        live_backend.conn.execute('SELECT 1/0')
    except Exception:
        live_backend.conn.rollback()
        live_backend._prepare_session()
    live_backend.get_note('missing')
    live_backend.conn.execute('GRANT SELECT, INSERT, UPDATE, DELETE ON ALL TABLES IN SCHEMA public TO kognos_reader')
    live_backend.conn.execute('GRANT USAGE, SELECT ON ALL SEQUENCES IN SCHEMA public TO kognos_reader')
    live_backend.conn.commit()
    try:
        other = PostgresAgeIndexBackend(dsn=reader, graph_name=live_backend.graph_name)
    except Exception as exc:
        pytest.fail(f'non-superuser connect failed: {exc}')
    try:
        other.get_note('missing')
        other.record_signal('reader-write', {'ok': True})
        assert other.list_signals()
    finally:
        other.close()


def test_live_neo4j_space_separated_closure_dates(live_backend, tmp_path):
    if not hasattr(live_backend, 'driver'):
        pytest.skip('neo4j only')
    from kognos.models import CatalogFilter
    from kognos.vault import write_end_record
    vault = tmp_path / 'vault'
    vault.mkdir()
    (vault / 'a.md').write_text('---\ncollection: policies\nzones: [advisory]\nclassification: internal\napproval_status: approved\nvalid_from: 2020-01-01\nrecorded_at: 2020-01-01\n---\nhello\n')
    live_backend.sync_vault(vault)
    write_end_record(vault, {'note_id': 'a', 'valid_to': '2023-01-01 10:00', 'recorded_until': '2024-01-01'})
    live_backend.sync_vault(vault)
    live_backend.filter_catalog(CatalogFilter(collections=['policies'], zones=['advisory'], max_classification='internal', as_of_valid='2023-01-02', as_of_recorded='2024-01-02'))


def test_live_postgres_upgrade_from_step4_tables(live_backend, tmp_path):
    if not hasattr(live_backend, 'conn'):
        pytest.skip('postgres only')
    import os
    from kognos.adapters.postgres import PostgresAgeIndexBackend
    graph = live_backend.graph_name + '_up'
    upgraded = PostgresAgeIndexBackend(dsn=os.environ['KOGNOS_TEST_POSTGRES_DSN'], graph_name=graph)
    try:
        upgraded.ensure_schema()
        vault = tmp_path / 'vault'
        vault.mkdir()
        (vault / 'a.md').write_text('---\ncollection: policies\nzones: [advisory]\nclassification: internal\napproval_status: approved\n---\nhello\n')
        upgraded.sync_vault(vault)
        tables = ('kognos_notes', 'kognos_sections', 'kognos_edges', 'kognos_vectors', 'kognos_signals', 'kognos_proposals', 'kognos_end_records', 'kognos_meta')
        for table in tables:
            if upgraded.conn.execute("SELECT to_regclass(%s)", (f'ag_catalog.{table}',)).fetchone()[0]:
                upgraded.conn.execute(f'DROP TABLE ag_catalog.{table} CASCADE')
            if upgraded.conn.execute("SELECT to_regclass(%s)", (f'public.{table}',)).fetchone()[0]:
                upgraded.conn.execute(f'ALTER TABLE public.{table} SET SCHEMA ag_catalog')
        upgraded.conn.commit()
        upgraded.ensure_schema()
        assert upgraded.get_note('a')['note_id'] == 'a'
        assert upgraded.conn.execute("SELECT to_regclass('public.kognos_notes')").fetchone()[0]
        assert upgraded.conn.execute("SELECT to_regclass('ag_catalog.kognos_notes')").fetchone()[0] is None
    finally:
        upgraded.close()


def test_live_postgres_constructor_does_not_commit_caller_transaction(live_backend):
    if not hasattr(live_backend, 'conn'):
        pytest.skip('postgres only')
    import os
    import psycopg
    from kognos.adapters.postgres import PostgresAgeIndexBackend
    conn = psycopg.connect(os.environ['KOGNOS_TEST_POSTGRES_DSN'])
    try:
        conn.execute('CREATE TABLE IF NOT EXISTS kognos_tx_probe (id integer)')
        conn.commit()
        conn.execute('INSERT INTO kognos_tx_probe VALUES (1)')
        backend = PostgresAgeIndexBackend(connection=conn, graph_name=live_backend.graph_name)
        conn.rollback()
        assert conn.execute('SELECT count(*) FROM kognos_tx_probe').fetchone()[0] == 0
        backend.conn = conn
    finally:
        conn.close()


