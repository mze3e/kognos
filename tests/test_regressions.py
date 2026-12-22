import json
import math
import sqlite3
from dataclasses import replace
from pathlib import Path

import pytest

from kognos.cli import main
from kognos.embeddings import HashEmbeddingProvider
from kognos.index import IndexBackend, SqliteIndex
from kognos.models import CatalogFilter, SearchHit
from kognos.service import FirmBrainService
from kognos.vault import load_note


def note(body, classification='internal', status='approved', extra=''):
    return f'---\ncollection: policies\nzones: [advisory]\nclassification: {classification}\napproval_status: {status}\n{extra}---\n{body}'


def test_sync_failure_commits_changes_and_deletions(setup, tmp_path, capsys):
    vault, index, caller = setup
    (vault / 'a.md').write_text(note('revoked', 'restricted'))
    (vault / 'b.md').unlink()
    (vault / 'c.md').write_text('---\nbroken')
    summary = index.sync_vault(vault)
    assert summary['updated'] == summary['removed'] == 1
    assert summary['failed'][0]['path'] == 'c.md'
    assert not index.filter_catalog(CatalogFilter(max_classification='internal', allow_drafts=True))
    assert FirmBrainService(index).health()['status'] == 'degraded'
    assert main(['index', '--vault', str(vault), '--db', str(tmp_path / 'db')]) == 1
    assert 'failed=' in capsys.readouterr().out


@pytest.mark.parametrize('rebuild', [False, True])
def test_read_once_even_if_file_changes_during_embedding(tmp_path, rebuild):
    root = tmp_path / 'vault'; root.mkdir()
    path = root / 'a.md'; path.write_text(note('old'))
    class Provider(HashEmbeddingProvider):
        def embed_texts(self, texts):
            path.write_text(note('new', 'restricted'))
            return super().embed_texts(texts)
    index = SqliteIndex(embedding_provider=Provider(8))
    (index.rebuild_from_vault if rebuild else index.sync_vault)(root)
    assert index.conn.execute('select classification from notes').fetchone()[0] == 'internal'
    index.embedding_provider = None
    index.conn.execute('delete from vectors'); index.conn.commit()
    assert index.sync_vault(root)['updated'] == 1
    assert index.conn.execute('select classification from notes').fetchone()[0] == 'restricted'


def test_remote_governance_and_empty_sections(tmp_path):
    root = tmp_path / 'v'; root.mkdir()
    (root / 'a.md').write_text(note('# Empty\n## Public\nvisible\n## Secret\nhidden', extra='sections:\n  - anchor: secret\n    classification: confidential\n'))
    (root / 'b.md').write_text(note('draft', status='draft'))
    (root / 'c.md').write_text(note('withdrawn', status='withdrawn'))
    class Remote(HashEmbeddingProvider):
        is_local = False
        def __init__(self): super().__init__(8); self.sent = []
        def embed_texts(self, texts): self.sent.extend(texts); return super().embed_texts(texts)
    provider = Remote(); index = SqliteIndex(embedding_provider=provider)
    index.sync_vault(root); assert not provider.sent
    index = SqliteIndex(embedding_provider=provider, remote_max_classification='internal')
    index.sync_vault(root)
    assert provider.sent and all(x.strip() for x in provider.sent)
    assert any('Empty' in x for x in provider.sent)
    assert all('hidden' not in x and 'draft' not in x and 'withdrawn' not in x for x in provider.sent)


def test_provider_signature_health_and_query(setup):
    vault, _, caller = setup
    index = SqliteIndex(vectorize=True); index.sync_vault(vault)
    service = FirmBrainService(index)
    for provider in (None, HashEmbeddingProvider(7)):
        index.embedding_provider = provider
        assert service.health()['status'] == 'degraded'
        with pytest.raises(ValueError, match='matching embedding provider'): service.get_context_pack(caller, 'alpha')
    provider = HashEmbeddingProvider(); provider.model_name = 'different'; index.embedding_provider = provider
    with pytest.raises(ValueError): service.get_context_pack(caller, 'alpha')


def test_vector_threshold_and_validation(setup):
    vault, _, caller = setup
    index = SqliteIndex(vectorize=True); index.sync_vault(vault)
    assert not index.search_vector([0.0] * 256)
    assert not index.search_vector(index.embedding_provider.embed_query('alpha'), min_score=1.1)
    for vector in ([math.nan] * 256, [math.inf] * 256, [1]):
        with pytest.raises(ValueError): index.search_vector(vector)
    index.embedding_provider.embed_query = lambda text: [math.nan] * 256
    with pytest.raises(ValueError): FirmBrainService(index).get_context_pack(caller, 'alpha')


def test_rrf_pool_and_score_breakdown(setup, monkeypatch):
    _, index, caller = setup
    a = SearchHit('a', 'a.md', 'public', 'A', 'internal', 'h', 'x', 2)
    b = SearchHit('b', 'b.md', 'next', 'B', 'internal', 'h', 'x', 1)
    c = SearchHit('c', 'c.md', 'draft', 'C', 'internal', 'h', 'x', 1)
    def text(*args, limit, **kwargs): assert limit >= 50; return [a, b][:limit]
    def vector(*args, limit, **kwargs): assert limit >= 50; return [c, b][:limit]
    monkeypatch.setattr(index, 'search_text', text); monkeypatch.setattr(index, 'search_vector', vector)
    service = FirmBrainService(index)
    result = service.get_context_pack(replace(caller, allow_drafts=True), 'x', query_vector=[1], limit=1)
    assert result['citations'][0]['note_id'] == 'b'
    citation = service.get_context_pack(caller, 'x', vector_weight=0)['citations'][0]
    assert citation['score_type'] == 'rrf'
    assert citation['score'] == pytest.approx(sum(x['contribution'] for x in citation['score_breakdown'].values()))


def test_single_catalog_snapshot(setup, monkeypatch):
    _, index, caller = setup
    original = index.filter_catalog; calls = []
    def once(*args, **kwargs):
        calls.append(1)
        return original(*args, **kwargs) if len(calls) == 1 else []
    monkeypatch.setattr(index, 'filter_catalog', once)
    assert FirmBrainService(index).get_context_pack(caller, 'alpha', vector_weight=0)['citations']
    assert len(calls) == 1


def test_cli_vector_lifecycle(setup, tmp_path, capsys):
    vault, _, _ = setup; db = str(tmp_path / 'db')
    assert main(['index', '--vault', str(vault), '--db', db, '--vectorize']) == 0
    assert main(['index', '--vault', str(vault), '--db', db]) == 0
    assert main(['index', '--vault', str(vault), '--db', db, '--rebuild']) == 0
    assert main(['index', '--vault', str(vault), '--db', db, '--rebuild', '--drop-vectors']) == 0
    with sqlite3.connect(db) as conn: assert conn.execute('select count(*) from vectors').fetchone()[0] == 0
    assert 'Traceback' not in capsys.readouterr().err


def test_caller_vectors_preserved(setup):
    vault, index, _ = setup
    index.index_note(load_note(vault / 'a.md', vault), [1, 0])
    before = list(index.conn.execute('select embedding_json from vectors where note_id="a"'))
    index.sync_vault(vault)
    assert list(index.conn.execute('select embedding_json from vectors where note_id="a"')) == before


def test_paths_versions_and_schema(setup, monkeypatch):
    import kognos.index as module
    vault, index, _ = setup
    assert all(not Path(r['path']).is_absolute() for r in index.filter_catalog(CatalogFilter(allow_drafts=True)))
    monkeypatch.setattr(module, 'PARSER_VERSION', 'new')
    assert index.sync_vault(vault)['updated'] == 3
    assert index.conn.execute("select value from metadata where key='parser_version'").fetchone()[0] == 'new'
    assert 'embedding_provider' in IndexBackend.__annotations__
    for table in ('note_zones', 'sections', 'vectors', 'edges'):
        assert index.conn.execute(f'pragma index_list({table})').fetchall()
    assert index.conn.execute("select name from sqlite_master where name='fts_rows_note'").fetchone()


def test_secret_edges_and_status(setup):
    vault, index, caller = setup
    (vault / 'a.md').write_text(note('## Public\n[[b]]\n## Secret\n[[c]]', extra='sections:\n  - anchor: secret\n    classification: confidential\n'))
    (vault / 'c.md').write_text(note('target'))
    index.sync_vault(vault)
    f = CatalogFilter(collections=caller.collections, zones=caller.zones, max_classification='internal')
    assert [x.note_id for x in index.neighbours('a', max_hops=1, filters=f)] == ['b']
    (vault / 'b.md').write_text(note('target', status='draft')); index.sync_vault(vault)
    assert not index.neighbours('a', max_hops=1, filters=f)


def test_invalid_dates_and_large_search(tmp_path, setup):
    vault, index, _ = setup
    bad = tmp_path / 'bad.md'; bad.write_text(note('x', extra='valid_from: soon\n'))
    with pytest.raises(ValueError, match='valid_from'): load_note(bad, tmp_path)
    old = index.conn.setlimit(sqlite3.SQLITE_LIMIT_VARIABLE_NUMBER, 10)
    try: assert index.search_text('alpha')
    finally: index.conn.setlimit(sqlite3.SQLITE_LIMIT_VARIABLE_NUMBER, old)


def test_heading_anchor_directories_and_symlinks(tmp_path):
    root = tmp_path / 'v'; root.mkdir()
    (root / 'a.md').write_text(note('preamble\n# Root\nbody\n# Uniqueword\n'))
    (root / 'dir.md').mkdir()
    outside = tmp_path / 'outside.md'; outside.write_text(note('outside'))
    (root / 'escape.md').symlink_to(outside)
    index = SqliteIndex(vectorize=True); assert index.rebuild_from_vault(root) == 1
    assert index.search_text('Uniqueword')
    assert index.search_vector(index.embedding_provider.embed_query('Uniqueword'))
    anchors = [r[0] for r in index.conn.execute('select anchor from sections')]
    assert '__preamble__' in anchors and 'root' in anchors


def test_packaging_and_documentation():
    import tomllib
    project = tomllib.loads(Path('pyproject.toml').read_text())['project']
    assert project['version'] == '0.1.0' and project['dependencies'] == []
    assert {'openai', 'local-embeddings'} <= set(project['optional-dependencies'])
    assert 'Retrieval and indexing' in Path('README.md').read_text()


def test_unsigned_vectors_cannot_acquire_provider_signature(setup):
    vault, index, _ = setup
    index.index_note(load_note(vault / 'a.md', vault), [1, 0])
    index.embedding_provider = HashEmbeddingProvider(2)
    with pytest.raises(ValueError, match='no embedding signature'):
        index.sync_vault(vault)
