from dataclasses import replace
import json
import pytest
from kognos.models import TruthMapEntry
from kognos.service import AccessDeniedError, FirmBrainService, MCP_TOOLS, NotFoundError, ProposeLockedError, dispatch_mcp_tool
from kognos.vault import load_note


def test_identity_truth_and_source(setup):
    _, index, caller = setup
    service = FirmBrainService(index)
    assert service.whoami(caller)['caller_id'] == 'agent'
    assert service.get_truth_map(caller)['entries']
    assert service.resolve_source(caller, 'Policy') == {'answerable': True, 'owner': 'team'}
    assert not service.resolve_source(caller, 'unknown')['answerable']
    assert not service.resolve_source(replace(caller, zones=['other']), 'Policy')['answerable']
    service.truth_map = [TruthMapEntry('Private', 'owner', 'other', zones=['advisory'])]
    assert not service.resolve_source(caller, 'Private')['answerable']


def test_context_hybrid_and_redaction(setup):
    vault, index, caller = setup
    from kognos.embeddings import HashEmbeddingProvider
    index.embedding_provider = HashEmbeddingProvider(2)
    index.index_note(load_note(vault / 'a.md', vault), [1, 0])
    service = FirmBrainService(index)
    assert service.get_context_pack(caller, 'alpha')['passages']
    result = service.get_context_pack(caller, 'alpha', entity='a', query='alpha', query_vector=[1, 0])
    assert result['entity']['note_id'] == 'a'
    assert result['passages'][0]['score'] > 1 / 61
    assert all(p['anchor'] != 'secret' for p in result['passages'])
    with pytest.raises(AccessDeniedError):
        service.get_context_pack(replace(caller, collections=[]), 'alpha')


def test_playbook_approved_draft_and_scope(setup):
    vault, index, caller = setup
    path = vault / 'play.md'
    path.write_text('---\ntitle: Guide\ncollection: policies\nzones: [advisory]\nclassification: internal\napproval_status: approved\nplaybook_key: guide\nversion: 1\npublished_at: 2020-01-01\n---\nInstructions')
    index.index_note(load_note(path, vault))
    service = FirmBrainService(index)
    result = service.get_playbook(caller, 'guide')
    assert {k: result[k] for k in ('key', 'title', 'body', 'version', 'published_at', 'status')} == {'key': 'guide', 'title': 'Guide', 'body': 'Instructions', 'version': '1', 'published_at': '2020-01-01', 'status': 'published'}
    assert result['citation']['note_id'] == 'play'
    with pytest.raises(NotFoundError):
        service.get_playbook(replace(caller, zones=['other']), 'guide')
    path.write_text(path.read_text().replace('approval_status: approved', 'approval_status: draft'))
    index.index_note(load_note(path, vault))
    with pytest.raises(NotFoundError):
        service.get_playbook(replace(caller, allow_drafts=True), 'guide')
    with pytest.raises(NotFoundError):
        service.get_playbook(caller, 'missing')


def test_passage_and_grep_scope(setup):
    _, index, caller = setup
    service = FirmBrainService(index)
    assert 'password' not in service.get_passage(caller, 'a')['body']
    assert service.get_passage(caller, '*', 'grep', query='policy')['matches']
    assert not service.get_passage(caller, '*', 'grep', query='password')['matches']
    with pytest.raises(NotFoundError):
        service.get_passage(caller, 'a#secret')
    with pytest.raises(NotFoundError):
        service.get_passage(replace(caller, zones=['other']), 'a')


def test_signals_cursor(setup):
    _, index, caller = setup
    service = FirmBrainService(index)
    first = service.list_signals_since(caller, limit=1)
    second = service.list_signals_since(caller, first['cursor'], limit=1)
    assert first['signals'] and second['signals'] and first['signals'] != second['signals']
    with pytest.raises(ValueError):
        service.list_signals_since(caller, 'invalid')


def test_proposals_are_durable_locked_and_do_not_touch_vault(setup, tmp_path):
    vault, _, caller = setup
    from kognos.index import SqliteIndex
    db = tmp_path / 'proposals.sqlite'
    index = SqliteIndex(db)
    service = FirmBrainService(index, gate=lambda **kwargs: {'outcome': 'ALLOW', 'decision_id': 'd', 'evidence_id': 'e'})
    before = {p: p.read_bytes() for p in vault.rglob('*.md')}
    proposal = service.propose(caller, 'working', {'text': 'hello', 'run_id': 'run-1', 'expires_at': '2099-01-01'})
    index.close()
    index = SqliteIndex(db)
    row = index.conn.execute('SELECT * FROM proposals WHERE proposal_id=?', (proposal['proposalId'],)).fetchone()
    assert json.loads(row['payload'])['run_id'] == 'run-1'
    service = FirmBrainService(index)
    with pytest.raises(ProposeLockedError):
        service.propose(replace(caller, propose_locked=True), 'working', {'x': 1})
    with pytest.raises(ProposeLockedError):
        FirmBrainService(index, propose_locked=True).propose(caller, 'working', {'x': 1})
    with pytest.raises(ValueError):
        service.propose(caller, 'invalid', {'x': 1})
    assert before == {p: p.read_bytes() for p in vault.rglob('*.md')}
    index.close()


def test_health_and_dispatch(setup, monkeypatch):
    _, index, caller = setup
    service = FirmBrainService(index)
    assert service.health()['fts5_available']
    monkeypatch.setattr('kognos.index.check_fts5_available', lambda: False)
    assert service.health()['status'] == 'degraded'
    assert len(MCP_TOOLS) == 9 and all(t['description'] for t in MCP_TOOLS)
    assert dispatch_mcp_tool(service, caller, 'whoami', {})['caller_id'] == 'agent'
    with pytest.raises(NotFoundError):
        dispatch_mcp_tool(service, caller, 'missing', {})
