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
    (vault / 'play.md').write_text('---\nplaybook_key: sample\ncollection: policies\nzones: [advisory]\nclassification: internal\napproval_status: approved\n---\nhello\n')
    for path in vault_paths(vault): live_backend.index_note(load_note(path, vault))
    assert live_backend.get_note('play')['valid_to'] is None
    from kognos.vault import _instant
    assert _instant(live_backend.get_note('signal')['recorded_at']).isoformat().startswith('2020-01-01T00:00:00')
    service = FirmBrainService(live_backend, gate=lambda **kw: {'outcome': 'ALLOW', 'decision_id': 'd', 'evidence_id': 'e'})
    responses = [service.whoami(caller), service.get_truth_map(caller), service.get_context_pack(caller, 'what about hello'), service.get_playbook(caller, 'sample'), service.resolve_source(caller, 'Policy'), service.get_passage(caller, 'a'), service.list_signals_since(caller), service.propose(caller, 'working', {'text': 'hello', 'run_id': 'live-run'}), service.health(caller)]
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
