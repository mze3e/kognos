import builtins
from dataclasses import replace

import pytest

from kognos.cli import main
from kognos.embeddings import HashEmbeddingProvider, LocalEmbeddingProvider, OpenAIEmbeddingProvider
from kognos.index import SqliteIndex
from kognos.service import FirmBrainService


def test_hash_embeddings_and_optional_imports(monkeypatch):
    provider = HashEmbeddingProvider(64)
    assert provider.embed_query('Alpha beta') == provider.embed_texts(['Alpha beta'])[0]
    assert provider.embed_query('Alpha beta') == provider.embed_query('alpha BETA')
    assert len(provider.embed_query('alpha')) == 64
    assert provider.embed_query('') == [0.0] * 64
    with pytest.raises(ValueError):
        HashEmbeddingProvider(0)
    original = builtins.__import__

    def missing(name, *args, **kwargs):
        if name in ('openai', 'sentence_transformers'):
            raise ImportError(name)
        return original(name, *args, **kwargs)

    monkeypatch.setattr(builtins, '__import__', missing)
    with pytest.raises(ImportError, match='optional openai'):
        OpenAIEmbeddingProvider().embed_query('x')
    with pytest.raises(ImportError, match='sentence-transformers'):
        LocalEmbeddingProvider('model', 3).embed_query('x')


def test_hybrid_citations_and_scope(setup):
    vault, _, caller = setup
    index = SqliteIndex(vectorize=True)
    index.rebuild_from_vault(vault)
    service = FirmBrainService(index)
    result = service.get_context_pack(caller, 'alpha', query='alpha', rrf_k=10, text_weight=2, vector_weight=0.5)
    assert result['citations'] and len(result['citations']) == len(result['passages'])
    for citation in result['citations']:
        assert citation['anchor'] != 'secret'
        assert citation['classification'] == 'internal'
        assert 'source_ref' in citation and 'recorded_until' in citation
        assert citation['score'] == pytest.approx(sum(part['contribution'] for part in citation['score_breakdown'].values()))
    assert all(c['note_id'] != 'a' for c in service.get_context_pack(caller, 'alpha', as_of_valid='1900-01-01')['citations'])
    assert not service.get_context_pack(replace(caller, zones=['other']), 'alpha')['citations']
    assert not service.get_context_pack(caller, 'alpha', as_of_recorded='1900-01-01')['citations']
    with pytest.raises(ValueError):
        service.get_context_pack(caller, 'alpha', rrf_k=-1)


def test_incremental_and_cli(setup, tmp_path, capsys):
    vault, index, _ = setup
    before = index.conn.execute("SELECT indexed_at FROM notes WHERE note_id='b'").fetchone()[0]
    (vault / 'a.md').write_text((vault / 'a.md').read_text() + '\nChanged')
    (vault / 'c.md').unlink()
    (vault / 'new.md').write_text('---\nclassification: internal\n---\nNew note')
    summary = index.sync_vault(vault)
    assert {k: summary[k] for k in ('added', 'updated', 'removed', 'unchanged')} == {'added': 1, 'updated': 1, 'removed': 1, 'unchanged': 1}
    assert index.conn.execute("SELECT indexed_at FROM notes WHERE note_id='b'").fetchone()[0] == before
    assert FirmBrainService(index).health()['last_sync_summary']['failed'] == len(summary['failed'])
    assert index.sync_vault(vault)['unchanged'] == 3
    db = str(tmp_path / 'cli.db')
    assert main(['index', '--vault', str(vault), '--db', db, '--incremental']) == 0
    assert 'added=3' in capsys.readouterr().out
    assert main(['index', '--vault', str(vault), '--db', db, '--rebuild']) == 0
    assert 'Indexed notes: 3' in capsys.readouterr().out


def test_weighted_ranking_and_deterministic_ties(setup, monkeypatch):
    from kognos.models import SearchHit
    _, index, caller = setup
    a = SearchHit('a', 'a', 'public', 'Alpha', 'internal', 'hash', 'alpha', 1.0)
    b = SearchHit('b', 'b', 'next', 'b', 'internal', 'hash', 'alpha', 1.0)
    monkeypatch.setattr(index, 'search_text', lambda *args, **kwargs: [a, b])
    monkeypatch.setattr(index, 'search_vector', lambda *args, **kwargs: [b, a])
    service = FirmBrainService(index)
    assert service.get_context_pack(caller, 'alpha', query_vector=[1], text_weight=2)['passages'][0]['note_id'] == 'a'
    assert service.get_context_pack(caller, 'alpha', query_vector=[1], vector_weight=2)['passages'][0]['note_id'] == 'b'
    assert [p['note_id'] for p in service.get_context_pack(caller, 'alpha', query_vector=[1])['passages']] == ['a', 'b']


def test_enable_vectors_on_existing_index(setup):
    vault, index, _ = setup
    index.embedding_provider = HashEmbeddingProvider()
    assert index.sync_vault(vault)['updated'] == 3
    assert index.search_vector(index.embedding_provider.embed_query('alpha'))
    assert index.sync_vault(vault)['unchanged'] == 3
