"""Tests for the write-back authorization boundary."""
import pytest

from kognos import CallerContext, FirmBrainService, SqliteIndex


@pytest.fixture
def caller():
    return CallerContext('author', 'test', ['policies'], ['advisory'], 'internal')


@pytest.mark.parametrize(('tier', 'payload'), [
    ('working', {'run_id': 'run-1', 'expires_at': '2099-01-01'}),
    ('relationship', {'verifier': 'reviewer'}),
    ('institutional', {'knowledge_lead_approval': 'approval-1'}),
    ('verified_fact', {'source_ref': 'source-1'}),
])
def test_tiers_record_decision(tmp_path, caller, tier, payload):
    index = SqliteIndex(tmp_path / 'index.db')
    service = FirmBrainService(index, gate=lambda **kwargs: {'outcome': 'ALLOW', 'decision_id': 'decision-1', 'evidence_id': 'evidence-1'})
    result = service.propose(caller, tier, payload)
    assert result['decision_id'] == 'decision-1'
    assert index.conn.execute('select count(*) from proposals').fetchone()[0] == 1


@pytest.mark.parametrize('decision', [None, {'outcome': 'DENY'}, {'outcome': 'ESCALATE'}, {'outcome': 'HUMAN_APPROVAL'}, {'outcome': 'UNKNOWN'}])
def test_denied_proposal_does_not_write(tmp_path, caller, decision):
    index = SqliteIndex(tmp_path / 'index.db')
    service = FirmBrainService(index, gate=(lambda **kwargs: decision) if decision else None)
    with pytest.raises(PermissionError):
        service.propose(caller, 'working', {'run_id': 'run-1', 'expires_at': '2099-01-01'})
    assert index.conn.execute('select count(*) from proposals').fetchone()[0] == 0


def test_human_approval_and_tier_validation(tmp_path, caller):
    index = SqliteIndex(tmp_path / 'index.db')
    service = FirmBrainService(index, gate=lambda **kwargs: {'outcome': 'HUMAN_APPROVAL', 'approval_id': 'approval-1'})
    with pytest.raises(PermissionError):
        service.propose(caller, 'working', {'run_id': 'run-1', 'expires_at': '2099-01-01'})
    for tier, payload in [('working', {'text': 'x'}), ('relationship', {'verifier': 'author'}), ('institutional', {'text': 'x'}), ('verified_fact', {'source_ref': ' '})]:
        with pytest.raises(ValueError):
            service.propose(caller, tier, payload)


@pytest.fixture
def indexed_vault(tmp_path):
    from kognos.vault import load_note
    vault = tmp_path / 'vault'
    vault.mkdir()
    path = vault / 'old.md'
    path.write_text('---\ntitle: Old\ncollection: policies\nzones: [advisory]\nclassification: internal\napproval_status: approved\nvalid_from: 2020-01-01\nrecorded_at: 2020-01-01\nrun_id: run-1\nexpires_at: 2099-01-01\n---\nold content\n')
    index = SqliteIndex(tmp_path / 'index.db')
    index.sync_vault(vault)
    return vault, path, index, load_note(path, vault)


@pytest.mark.parametrize('decision', [None, {'outcome': 'DENY'}, {'outcome': 'ESCALATE'}, {'outcome': 'HUMAN_APPROVAL'}])
def test_write_operations_fail_closed(indexed_vault, caller, decision):
    vault, path, index, note = indexed_vault
    gate = (lambda **kwargs: decision) if decision else None
    service = FirmBrainService(index, gate=gate)
    files = {p: p.read_bytes() for p in vault.rglob('*') if p.is_file()}
    before = list(index.conn.iterdump())
    with pytest.raises(PermissionError):
        service.apply_writeback(caller, 'working', note)
    with pytest.raises(PermissionError):
        service.append_end_record(caller, vault, 'old', supersedes_payload={'note_id': 'new', 'body': 'new content'})
    assert files == {p: p.read_bytes() for p in vault.rglob('*') if p.is_file()}
    assert before == list(index.conn.iterdump())


def test_append_end_record_supersedes_and_rebuilds(indexed_vault, caller, tmp_path):
    from kognos import CatalogFilter
    vault, path, index, _ = indexed_vault
    original = path.read_bytes()
    service = FirmBrainService(index, gate=lambda **kw: {'outcome': 'ALLOW', 'decision_id': 'd1', 'evidence_id': 'e1', 'knowledge_lead_approval': 'lead-1'})
    event = service.append_end_record(caller, vault, 'old', '2021-01-01', None, 'replaced', {'note_id': 'new', 'body': 'new content'})
    assert path.read_bytes() == original
    assert event['decision_id'] == 'd1' and event['evidence_id'] == 'e1'
    assert index.list_signals()[-1]['payload'] == event
    def ids(db, valid, recorded):
        return {n['note_id'] for n in db.filter_catalog(CatalogFilter(as_of_valid=valid, as_of_recorded=recorded))}
    assert ids(index, '2020-06-01', '2021-06-01') == {'old'}
    assert ids(index, '2023-01-01', event['recorded_until']) == {'new'}
    with pytest.raises(ValueError):
        service.append_end_record(caller, vault, 'old')
    rebuilt = SqliteIndex(tmp_path / 'rebuilt.db')
    rebuilt.rebuild_from_vault(vault)
    assert ids(rebuilt, '2020-06-01', '2021-06-01') == {'old'}
    assert ids(rebuilt, '2023-01-01', event['recorded_until']) == {'new'}
    assert rebuilt.get_end_record('old') == event


@pytest.mark.parametrize(('valid_to', 'recorded_until'), [('2019-01-01', '2022-01-01'), ('2021-01-01', '2019-01-01')])
def test_reject_backdated_closure(indexed_vault, caller, valid_to, recorded_until):
    vault, _, index, _ = indexed_vault
    service = FirmBrainService(index, gate=lambda **kw: {'outcome': 'ALLOW', 'decision_id': 'd', 'evidence_id': 'e', 'knowledge_lead_approval': 'lead-1'})
    before = list(index.conn.iterdump())
    with pytest.raises(ValueError):
        service.append_end_record(caller, vault, 'old', valid_to, recorded_until)
    assert before == list(index.conn.iterdump())
    assert not (vault / '.kognos').exists()


def test_durable_signal_scope_and_pagination(tmp_path, caller):
    index = SqliteIndex(tmp_path / 'signals.db')
    service = FirmBrainService(index)
    from dataclasses import replace
    privileged = replace(caller, collections=['policies', 'other'], zones=['advisory', 'other'], max_classification='restricted')
    def emit(who, name, **kw):
        return service.emit_signal(who, name, {'name': name}, kw.get('collection', 'policies'), kw.get('zones', ['advisory']), kw.get('classification', 'internal'), kw.get('status', 'approved'), kw.get('occurred_at', '2020-01-01'))
    emit(caller, 'one')
    emit(privileged, 'collection', collection='other')
    emit(privileged, 'zone', zones=['other'])
    emit(privileged, 'classification', classification='restricted')
    emit(caller, 'draft', status='draft')
    emit(caller, 'future', occurred_at='2030-01-01')
    emit(caller, 'two')
    first = service.list_signals_since(caller, 'signal:0', limit=1, as_of='2025-01-01')
    second = service.list_signals_since(caller, first['next_cursor'], limit=1, as_of='2025-01-01')
    assert [first['signals'][0]['event_type'], second['signals'][0]['event_type']] == ['one', 'two']
    assert first['has_more'] and not second['has_more']
    all_later = service.list_signals_since(replace(caller, allow_drafts=True), 0, as_of='2031-01-01')
    assert [s['event_type'] for s in all_later['signals']] == ['one', 'draft', 'two']
    for invalid in [-1, True, 'signal:-1', 'signal:', 'nonsense']:
        with pytest.raises(ValueError):
            service.list_signals_since(caller, invalid)


def test_playbook_workflow_and_gate(tmp_path, caller):
    from dataclasses import replace
    index = SqliteIndex(tmp_path / 'playbooks.db')
    vault = tmp_path / 'vault'
    vault.mkdir()
    index.sync_vault(vault)
    allow = lambda **kw: {'outcome': 'ALLOW', 'decision_id': 'd', 'evidence_id': 'e', 'knowledge_lead_approval': 'lead-1'}
    service = FirmBrainService(index, gate=allow)
    reviewer = replace(caller, caller_id='reviewer')
    denied = FirmBrainService(index, gate=lambda **kw: {'outcome': 'HUMAN_APPROVAL', 'approval_id': 'x'})
    with pytest.raises(PermissionError):
        denied.create_playbook_draft(caller, 'guide', 'Guide', 'body', '1', 'policies', ['advisory'])
    service.create_playbook_draft(caller, 'guide', 'Guide', 'body', '1', 'policies', ['advisory'])
    with pytest.raises(LookupError):
        service.get_playbook(caller, 'guide', include_draft=True)
    assert service.get_playbook(replace(caller, allow_drafts=True), 'guide', include_draft=True)['status'] == 'draft'
    with pytest.raises(ValueError):
        service.publish_playbook(reviewer, 'guide', '1')
    service.submit_playbook_for_review(caller, 'guide', '1')
    with pytest.raises(PermissionError):
        service.publish_playbook(caller, 'guide', '1')
    with pytest.raises(PermissionError):
        denied.publish_playbook(reviewer, 'guide', '1')
    result = service.publish_playbook(reviewer, 'guide', '1')
    assert result['decision_id'] == 'd' and result['evidence_id'] == 'e'
    assert FirmBrainService(index).get_playbook(caller, 'guide')['status'] == 'published'
    with pytest.raises(PermissionError):
        denied.deprecate_playbook(reviewer, 'guide', '1')
    service.deprecate_playbook(reviewer, 'guide', '1')
    with pytest.raises(LookupError):
        service.get_playbook(caller, 'guide')
    assert service.get_playbook(caller, 'guide', include_deprecated=True)['status'] == 'deprecated'
    with pytest.raises(ValueError):
        service.publish_playbook(reviewer, 'guide', '1')
    with pytest.raises(LookupError):
        service.get_playbook(replace(caller, zones=['other']), 'guide', include_deprecated=True)


@pytest.mark.parametrize('backend', ['sqlite', 'postgres', 'neo4j'])
def test_signal_backend_parity(tmp_path, caller, backend):
    if backend == 'sqlite':
        index = SqliteIndex(tmp_path / 'parity.db')
    elif backend == 'postgres':
        from test_step4 import FakePostgresConnection
        from kognos.adapters.postgres import PostgresAgeIndexBackend
        index = PostgresAgeIndexBackend(connection=FakePostgresConnection())
    else:
        from test_step4 import FakeNeo4jDriver
        from kognos.adapters.neo4j import Neo4jIndexBackend
        index = Neo4jIndexBackend(driver=FakeNeo4jDriver())
    service = FirmBrainService(index)
    service.emit_signal(caller, 'test', {'value': 1}, 'policies', ['advisory'], occurred_at='2020-01-01')
    signal = service.list_signals_since(caller, 0, as_of='2021-01-01')['signals'][0]
    assert signal['payload'] == {'value': 1} and signal['collection'] == 'policies'
