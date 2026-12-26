import pytest

from kognos.models import CatalogFilter


def test_vector_minimum_score_is_inclusive(setup):
    vault, index, _ = setup
    index.index_note(_graph_note(vault, 'threshold'), embedding=[1.0, 0.0])
    hits = index.search_vector([1.0, 0.0], min_score=1.0)
    assert any(hit.note_id == 'threshold' for hit in hits)


def test_traversal_rejects_invalid_depth(setup):
    _, index, _ = setup
    for depth in (0, -1, 6):
        with pytest.raises(ValueError):
            index.neighbours('a', depth=depth)


def test_traversal_scoped_paths_and_no_write_transaction(setup):
    _, index, _ = setup
    filters = CatalogFilter(collections=['policies'], zones=['advisory'], max_classification='internal')
    hits = index.neighbours('a', depth=3, filters=filters)
    assert [hit.note_id for hit in hits] == ['b']
    assert hits[0].path == ['a', 'b']
    assert hits[0].edges[0]['anchor']
    assert hits[0].citations[0]['note_id'] == 'a'
    assert not index.conn.in_transaction
    assert not index.neighbours('a', depth=3, filters=filters, link_types=['unknown'])


def _graph_note(vault, name, target='', **fields):
    values = {'collection': 'policies', 'classification': 'internal', 'zones': '[advisory]',
              'approval_status': 'approved'}
    values.update(fields)
    front = '\n'.join(f'{key}: {value}' for key, value in values.items())
    (vault / f'{name}.md').write_text(f'---\n{front}\n---\n# Content\n{name} {target}\n')
    from kognos.vault import load_note
    return load_note(vault / f'{name}.md', vault)


def test_multihop_directions_cycles_and_context(setup):
    from kognos.service import FirmBrainService
    vault, index, caller = setup
    for name, target in [('a', 'related:: [[b]]'), ('b', 'related:: [[c]]'),
                         ('c', 'related:: [[a]] [[c]]')]:
        index.index_note(_graph_note(vault, name, target))
    scope = CatalogFilter(collections=['policies'], zones=['advisory'], max_classification='internal')
    hits = index.neighbours('a', depth=3, filters=scope, link_types=['related'])
    assert [h.path for h in hits] == [['a', 'b'], ['a', 'b', 'c']]
    assert [c['note_id'] for c in hits[-1].citations] == ['a', 'b']
    assert [h.note_id for h in index.neighbours('a', depth=1, direction='in', filters=scope)] == ['c']
    assert {h.note_id for h in index.neighbours('a', depth=1, direction='both', filters=scope)} == {'b', 'c'}
    pack = FirmBrainService(index).get_context_pack(caller, 'test', entity='a', depth=2, link_types=['related'])
    assert pack['graph_paths'][-1]['path'] == ['a', 'b', 'c']
    assert [c['note_id'] for c in pack['graph_paths'][-1]['citations']] == ['a', 'b']


@pytest.mark.parametrize('changes', [
    {'classification': 'restricted'}, {'zones': '[other]'}, {'collection': 'other'},
    {'approval_status': 'draft'}, {'valid_to': '2000-01-01'},
    {'valid_from': '2999-01-01'}, {'recorded_at': '2999-01-01'},
    {'recorded_until': '2000-01-01'},
])
def test_scoped_intermediate_nodes_block_traversal(setup, changes):
    vault, index, _ = setup
    index.index_note(_graph_note(vault, 'a', '[[b]]'))
    index.index_note(_graph_note(vault, 'b', '[[c]]', **changes))
    index.index_note(_graph_note(vault, 'c'))
    scope = CatalogFilter(collections=['policies'], zones=['advisory'], max_classification='internal')
    assert index.neighbours('a', depth=3, filters=scope) == []


def test_adapter_imports_and_injected_connections():
    from kognos.adapters import create_index_backend
    from kognos.adapters.postgres import PostgresAgeIndexBackend
    from kognos.adapters.neo4j import Neo4jIndexBackend

    class Connection:
        closed = False
        def close(self):
            self.closed = True

    for name, cls, argument in [('postgres', PostgresAgeIndexBackend, 'connection'),
                                ('neo4j', Neo4jIndexBackend, 'driver')]:
        connection = Connection()
        backend = create_index_backend(name, **{argument: connection})
        assert isinstance(backend, cls)
        backend.close()
        assert connection.closed is False


@pytest.mark.parametrize('name', ['', '1graph', 'foo-bar', 'graph;drop', 'a\n'])
def test_postgres_rejects_invalid_graph_name(name):
    from kognos.adapters.postgres import PostgresAgeIndexBackend
    with pytest.raises(ValueError):
        PostgresAgeIndexBackend(connection=object(), graph_name=name)


@pytest.mark.parametrize(('module', 'backend', 'message'), [
    ('psycopg', 'postgres', "PostgreSQL adapter requires optional dependencies. Install with: pip install 'kognos[postgres]'"),
    ('neo4j', 'neo4j', "Neo4j adapter requires optional dependencies. Install with: pip install 'kognos[neo4j]'"),
])
def test_adapter_missing_driver(monkeypatch, module, backend, message):
    import sys
    from kognos.adapters import create_index_backend
    monkeypatch.setitem(sys.modules, module, None)
    with pytest.raises(ImportError) as error:
        create_index_backend(backend)
    assert str(error.value) == message


class FakePostgresConnection:
    """Small SQL-backed psycopg stand-in; records the original PostgreSQL calls."""
    def __init__(self):
        import sqlite3
        self.db = sqlite3.connect(':memory:')
        self.calls = []
        self.closed = False
        self.db.executescript('''
        CREATE TABLE kognos_notes (graph_name text not null, note_id text, path text, title text, ontology_class text, collection text, classification text, zones text, owner text, source_ref text, approval_status text, retention_date text, supersedes text, content_hash text, valid_from text, valid_to text, recorded_at text, recorded_until text, playbook_key text, version text, published_at text, body text, raw_text text, indexed_at text, primary key(graph_name,note_id));
        CREATE TABLE kognos_sections (graph_name text not null, note_id text, anchor text, heading text, level integer, classification text, body text, position integer, primary key(graph_name,note_id,anchor));
        CREATE TABLE kognos_edges (graph_name text not null, source_id text, target_id text, relation text, classification text, anchor text, primary key(graph_name,source_id,target_id,relation,anchor));
        CREATE TABLE kognos_vectors (graph_name text not null, note_id text, anchor text, embedding text, dimensions integer, model_signature text, primary key(graph_name,note_id,anchor));
        CREATE TABLE kognos_end_records (graph_name text not null, note_id text not null, event_json text not null, primary key(graph_name,note_id));
        CREATE TABLE kognos_meta (graph_name text not null, key text, value text, primary key(graph_name,key));
        CREATE TABLE kognos_signals (id integer primary key autoincrement, graph_name text not null, event_type text, payload text, created_at text);
        CREATE TABLE kognos_proposals (proposal_id text, graph_name text not null, kind text, payload text, submitted_by text, status text, created_at text, primary key(graph_name,proposal_id));
        CREATE TABLE kognos_note_events (graph_name text not null, seq integer primary key autoincrement, note_id text, field text, timestamp text, scope text);
        ''')

    def execute(self, sql, params=()):
        import json
        import math
        self.calls.append((sql, params))
        if sql.startswith(('CREATE ', 'ALTER TABLE kognos_note_events', 'SELECT pg_advisory_xact_lock', 'SELECT attname', 'SELECT indexname', 'LOAD ', 'SET search_path', 'SELECT ag_catalog.create_graph', 'SELECT * FROM ag_catalog.cypher')):
            return self.db.execute('SELECT 1 WHERE 0')
        if 'to_tsvector' in sql or '<=>' in sql:
            rows = self.db.execute('''SELECT n.note_id,n.path,s.anchor,n.title,s.classification,n.content_hash,s.body,s.heading,v.embedding
                FROM kognos_notes n JOIN kognos_sections s ON s.graph_name=n.graph_name AND s.note_id=n.note_id
                LEFT JOIN kognos_vectors v ON v.graph_name=s.graph_name AND v.note_id=s.note_id AND v.anchor=s.anchor WHERE n.graph_name=?''', (params[1],)).fetchall()
            hits = []
            for *record, heading, embedding in rows:
                if 'to_tsvector' in sql:
                    terms = [term.strip() for term in params[0].lower().split('|')]
                    text = (record[3] + ' ' + heading + ' ' + record[6]).lower()
                    if not terms or not any(t in text for t in terms): continue
                    score = sum(1 + text.count(t) for t in terms if t in text)
                else:
                    if embedding is None: continue
                    v, q = json.loads(embedding), json.loads(params[0])
                    denom = math.sqrt(sum(x*x for x in v) * sum(x*x for x in q))
                    score = sum(a*b for a,b in zip(v,q))/denom if denom else 0
                    if score <= 0 or score < params[4]: continue
                hits.append((*record, score))
            hits.sort(key=lambda r: (-r[-1], r[0], r[2]))
            class Results:
                def fetchall(self): return hits
            return Results()
        params = tuple(json.dumps(v) if isinstance(v, list) else v for v in params)
        sql = sql.replace('%s', '?').replace('::vector', '').replace('::text', '')
        cur = self.db.execute(sql, params)
        if sql.startswith('SELECT note_id,path,title,ontology_class,collection,classification,zones'):
            rows = cur.fetchall()
            class Results:
                def fetchall(self): return [r[:6] + (json.loads(r[6]),) + r[7:] for r in rows]
                def fetchone(self): return self.fetchall()[0] if rows else None
            return Results()
        return cur

    def commit(self): self.db.commit()
    def rollback(self): self.db.rollback()
    def close(self):
        self.closed = True
        self.db.close()


@pytest.fixture
def postgres_backend():
    from kognos.adapters.postgres import PostgresAgeIndexBackend
    conn = FakePostgresConnection()
    backend = PostgresAgeIndexBackend(connection=conn)
    backend.ensure_schema()
    backend.ensure_schema()
    return backend


def test_postgres_index_search_vectors_and_health(postgres_backend, tmp_path):
    backend = postgres_backend
    backend.index_note(_graph_note(tmp_path, 'a', 'related:: [[b]]'), vectors=[1, 0], model_signature='model')
    backend.index_note(_graph_note(tmp_path, 'b'), vectors=[0.5, 0.5], model_signature='model')
    scope = CatalogFilter(collections=['policies'], zones=['advisory'], max_classification='internal')
    assert [h.note_id for h in backend.search_text('a', filters=scope)] == ['a']
    assert [h.note_id for h in backend.search_vector([1, 0], filters=scope, min_score=1, model_signature='model')] == ['a']
    for vector in ([float('nan'), 0], [1], [float('inf'), 0]):
        with pytest.raises(ValueError): backend.search_vector(vector, model_signature='model')
    with pytest.raises(ValueError): backend.search_vector([1, 0], model_signature='other')
    with pytest.raises(ValueError): backend.index_note(_graph_note(tmp_path, 'c'), vectors=[1], model_signature='model')
    with pytest.raises(ValueError): backend.index_note(_graph_note(tmp_path, 'c'), vectors=[1, 0], model_signature='other')
    health = backend.health()
    assert (health['note_count'], health['edge_count'], health['vector_count'], health['age_graph']) == (2, 1, 2, 'kognos_graph')
    assert backend.remove_note('a') and not backend.remove_note('a')
    assert backend.health()['note_count'] == 1
    sql = '\n'.join(q for q, _ in backend.conn.calls)
    assert all(term in sql for term in ('%s', 'to_tsvector', '<=>', 'ag_catalog.cypher'))


def test_postgres_scope_and_temporal(postgres_backend, tmp_path):
    b = postgres_backend
    b.index_note(_graph_note(tmp_path, 'a', valid_from='2020-01-01', valid_to='2030-01-01', recorded_at='2021-01-01', recorded_until='2029-01-01'))
    for scope in (CatalogFilter(collections=[]), CatalogFilter(zones=[])):
        assert not b.filter_catalog(scope)
        assert not b.search_text('a', filters=scope)
        assert not b.neighbours('a', filters=scope)
    assert len(b.filter_catalog(CatalogFilter(as_of_valid='2025-01-01', as_of_recorded='2025-01-01'))) == 1
    assert not b.filter_catalog(CatalogFilter(as_of_valid='2030-01-01', as_of_recorded='2025-01-01'))
    assert not b.filter_catalog(CatalogFilter(as_of_valid='2025-01-01', as_of_recorded='2029-01-01'))


def test_postgres_graph_paths_and_rebuild(postgres_backend, tmp_path):
    b = postgres_backend
    for name, target in [('a','related:: [[b]]'), ('b','related:: [[c]]'), ('c','related:: [[a]]')]:
        b.index_note(_graph_note(tmp_path, name, target))
    scope = CatalogFilter(collections=['policies'], zones=['advisory'], max_classification='internal')
    hits = b.neighbours('a', depth=3, filters=scope, link_types=['related'])
    assert [h.path for h in hits] == [['a','b'], ['a','b','c']]
    assert [c['note_id'] for c in hits[-1].citations] == ['a','b']
    assert [h.note_id for h in b.neighbours('a', depth=1, direction='in', filters=scope)] == ['c']
    assert {h.note_id for h in b.neighbours('a', depth=1, direction='both', filters=scope)} == {'b','c'}
    assert not b.neighbours('a', filters=scope, link_types=['other'])
    for depth in (0, 6, True):
        with pytest.raises(ValueError): b.neighbours('a', depth=depth)
    assert b.rebuild_from_vault(tmp_path) == 3
    assert b.health()['note_count'] == 3


@pytest.mark.parametrize('changes', [
    {'classification':'restricted'}, {'zones':'[other]'}, {'collection':'other'},
    {'approval_status':'draft'}, {'valid_to':'2000-01-01'}, {'recorded_until':'2000-01-01'},
])
def test_postgres_graph_blocks_scoped_intermediate(postgres_backend, tmp_path, changes):
    b = postgres_backend
    b.index_note(_graph_note(tmp_path, 'a', '[[b]]'))
    b.index_note(_graph_note(tmp_path, 'b', '[[c]]', **changes))
    b.index_note(_graph_note(tmp_path, 'c'))
    scope = CatalogFilter(collections=['policies'], zones=['advisory'], max_classification='internal')
    assert not b.neighbours('a', depth=3, filters=scope)


class FakeNeo4jDriver:
    """Record Cypher and emulate the graph operations used by the adapter."""
    def __init__(self):
        self.calls = []
        self.notes = {}
        self.sections = {}
        self.edges = []
        self.closed = False
        self.signals = []
        self.meta = {}
        self.proposals = []
        self.end_records = {}
        self.end_history = []
        self.note_events = []

    def session(self, database=None):
        return self

    def __enter__(self): return self
    def __exit__(self, *args): pass
    def close(self): self.closed = True
    def begin_transaction(self):
        import copy
        self._snapshot = copy.deepcopy((self.notes, self.sections, self.edges, self.meta, self.signals, self.proposals, self.end_records, self.end_history))
        return self
    def commit(self): self._snapshot = None
    def rollback(self):
        self.notes, self.sections, self.edges, self.meta, self.signals, self.proposals, self.end_records, self.end_history = self._snapshot
        self._snapshot = None

    def run(self, cypher, params):
        import math
        from datetime import datetime, timezone
        from kognos.vault import _instant
        self.calls.append((cypher, params.copy()))
        namespace = params['index_id']
        # Keep the original simple keys for the default namespace.
        def key(note_id): return note_id if namespace == 'kognos_default' else (namespace, note_id)
        def owns(n): return n.get('index_id', 'kognos_default') == namespace
        def clean(props): return {k: v for k, v in props.items() if v is not None}
        if cypher.startswith(('CREATE CONSTRAINT', 'DROP CONSTRAINT', 'CREATE INDEX')): return []
        if cypher.startswith('MATCH (h:KognosEndHistory'):
            self.end_history = [h for h in self.end_history if h['index_id'] != namespace]; return []
        if cypher.startswith('CREATE (h:KognosEndHistory'):
            self.end_history.append(params.copy()); return []
        if cypher.startswith('MATCH (e:KognosNoteEvent'):
            return [dict(seq=e['seq'], note_id=e['note_id'], field=e['field'], timestamp=e['timestamp'], scope=e.get('scope')) for e in self.note_events if e['index_id'] == namespace and e['seq'] > params['after']]
        if cypher.startswith("MERGE (m:KognosMeta {index_id: $index_id, key: 'note_event_seq'})"):
            for event in params['events']:
                previous = [e for e in self.note_events if e['index_id'] == namespace and all(e[k] == event[k] for k in ('note_id', 'field', 'timestamp'))]
                if not previous or previous[-1].get('scope') != event.get('scope'):
                    seq = self.meta.get((namespace, 'note_event_seq'), 0) + 1
                    self.meta[(namespace, 'note_event_seq')] = seq
                    self.note_events.append({**event, 'index_id': namespace, 'seq': seq})
            return [{'count': len(params['events'])}]
        if cypher.startswith('MATCH (e:KognosEndRecord'):
            if 'DELETE e' in cypher:
                self.end_records = {k:v for k,v in self.end_records.items() if k[0] != namespace}
                return []
            if 'RETURN e.note_id AS note_id' in cypher:
                return [{'note_id': key[1]} for key in self.end_records if key[0] == namespace]
            event = self.end_records.get((namespace, params['note_id']))
            return [{'event_json': event['event_json']}] if event else []
        if cypher.startswith('CREATE (e:KognosEndRecord'):
            self.end_records[(namespace, params['note_id'])] = params.copy()
            return []
        if cypher.startswith('MERGE (m:KognosMeta'):
            if 'signal_sequence' in cypher:
                ident = self.meta.get((namespace, 'signal_sequence'), 0) + 1
                self.meta[(namespace, 'signal_sequence')] = ident
                self.signals.append(dict(index_id=namespace, id=ident, event_type=params['event_type'], payload=params['payload'], created_at=params['created_at']))
                return [{'id': ident}]
            self.meta[(namespace, params['key'])] = params['value']; return []
        if cypher.startswith('CREATE (p:KognosProposal'):
            self.proposals.append(clean(params)); return [{'id': params['proposal_id']}]
        if 'MATCH (m:KognosMeta' in cypher and 'key: $key' in cypher:
            value = self.meta.get((namespace, params['key']))
            return [{'value': value}] if value is not None else []
        if 'MATCH (m:KognosMeta' in cypher:
            return [dict(key=k[1], value=v) for k, v in self.meta.items() if k[0] == namespace]
        if 'MATCH (s:KognosSignal' in cypher:
            return [{'item': s.copy()} for s in self.signals if s['index_id'] == namespace and s['id'] > params['after_id']][:params['limit']]
        if cypher.startswith('MATCH (s:KognosSection') and 'DETACH DELETE s' in cypher:
            self.sections = {k: v for k, v in self.sections.items() if not owns(v)}; return []
        if cypher.startswith('MATCH (n:KognosNote') and 'DETACH DELETE n' in cypher:
            self.notes = {k: v for k, v in self.notes.items() if not owns(v)}
            self.edges = [(src, e) for src, e in self.edges if e.get('index_id', 'kognos_default') != namespace]; return []
        if 'size(s.embedding) AS dimensions' in cypher:
            for section in self.sections.values():
                if owns(section) and section.get('embedding') is not None:
                    return [dict(dimensions=len(section['embedding']), model_signature=section.get('model_signature'))]
            return []
        if cypher.startswith('MERGE (n:KognosNote'):
            note_id = key(params['note_id'])
            self.notes[note_id] = clean(params['props'])
            self.sections = {k: v for k, v in self.sections.items() if k[0] != note_id}
            self.sections.update({(note_id, s['anchor']): clean(s) for s in params['sections']})
            self.edges = [e for e in self.edges if e[0] != note_id]
            self.edges.extend((note_id, {**e, 'index_id': namespace, 'target': key(e['target'])}) for e in params['edges'])
            return [{'note_id': note_id}]
        if 'RETURN existed' in cypher:
            note_id = key(params['note_id'])
            if note_id not in self.notes: return []
            existed = self.notes[note_id].get('indexed', False)
            self.notes[note_id] = dict(index_id=namespace, note_id=params['note_id'], indexed=False)
            self.sections = {k: v for k, v in self.sections.items() if k[0] != note_id}
            self.edges = [(src, e) for src, e in self.edges if src != note_id]
            return [{'existed': existed}]
        if cypher.startswith('MATCH (n) WHERE'):
            self.notes.clear(); self.sections.clear(); self.edges.clear()
            return []
        if 'AS note_count' in cypher:
            return [dict(note_count=sum(owns(n) and n.get('indexed', False) for n in self.notes.values()), section_count=sum(owns(s) for s in self.sections.values()), edge_count=sum(e.get('index_id') == namespace for _, e in self.edges), vector_count=sum(owns(s) and s.get('embedding') is not None for s in self.sections.values()))]
        if 'RETURN properties(n) AS item' in cypher:
            return [{'item': n.copy()} for n in self.notes.values() if owns(n) and n.get('indexed') and (('note_id' not in params or n['note_id'] == params['note_id']) and ("ontology_class = 'Signal'" not in cypher or n.get('ontology_class') == 'Signal'))]
        if 'RETURN properties(s) AS item' in cypher:
            return [{'item': s.copy()} for s in self.sections.values() if owns(s) and s['note_id'] == params['note_id'] and (params['anchor'] is None or s['anchor'] == params['anchor'])]
        if 'n.content_hash AS content_hash' in cypher and 'n.note_id AS note_id' in cypher and 's.anchor' not in cypher:
            return [dict(note_id=n['note_id'], content_hash=n['content_hash']) for n in self.notes.values() if owns(n) and n.get('indexed')]
        def allowed(n):
            if not owns(n) or not n.get('indexed'): return False
            current = self.end_records.get((namespace, n['note_id']))
            replaced = [h for h in self.end_history if h['index_id'] == namespace and h['note_id'] == n['note_id']]
            for event in ([current] if current else []) + replaced:
                if _instant(params['recorded']) >= _instant(event['recorded_until']) and _instant(params['valid']) >= _instant(event['valid_to']): return False
            if params['collections'] is not None and n['collection'] not in params['collections']: return False
            if params['zones'] is not None and not set(n.get('zones', [])).intersection(params['zones']): return False
            if n['classification'] not in params['classifications'] or n['approval_status'] not in params['statuses']: return False
            if params['owner'] is not None and n.get('owner') != params['owner']: return False
            if params['ontology_class'] is not None and n.get('ontology_class') != params['ontology_class']: return False
            for start, end, point in [('valid_from', 'valid_to', params['valid']), ('recorded_at', 'recorded_until', params['recorded'])]:
                if n.get(start) and _instant(n[start]) > _instant(point): return False
                if n.get(end) and _instant(point) >= _instant(n[end]): return False
            if n.get('run_id') not in (None, '') and not n.get('expires_at') and not n.get('source_ref') and not n.get('verifier') and not n.get('knowledge_lead_approval'): return False
            return True
        if 'properties(n) AS note' in cypher:
            return [{'note': n.copy()} for n in sorted(self.notes.values(), key=lambda n: n['note_id']) if allowed(n)]
        if 'properties(n) AS source' in cypher:
            return [dict(source=self.notes[src], target=self.notes[e['target']], edge=e)
                    for src, e in self.edges if src in self.notes and e['target'] in self.notes
                    and allowed(self.notes[src]) and allowed(self.notes[e['target']])
                    and e['classification'] in params['classifications']
                    and (params['link_types'] is None or e['link_type'] in params['link_types'])]
        results = []
        for (note_id, anchor), s in self.sections.items():
            n = self.notes[note_id]
            if not allowed(n) or s['classification'] not in params['classifications']: continue
            if 'terms' in params:
                text = (n['title'] + ' ' + s['heading'] + ' ' + s['body']).lower()
                if not any(t in text for t in params['terms']): continue
                score = sum(text.count(t) for t in params['terms'])
            else:
                v = s.get('embedding')
                if v is None: continue
                q = params['vector']; norm = math.sqrt(sum(x*x for x in v) * sum(x*x for x in q))
                score = sum(x*y for x, y in zip(v, q)) / norm if norm else 0
                if score <= 0 or score < params['min_score']: continue
            results.append(dict(note_id=note_id, path=n['path'], anchor=anchor, title=n['title'], classification=s['classification'], content_hash=n['content_hash'], body=s['body'], expires_at=n.get('expires_at'), score=score))
        return sorted(results, key=lambda r: (-r['score'], r['note_id'], r['anchor']))


@pytest.fixture
def conformance_backend(backend_kind, tmp_path):
    if backend_kind == 'sqlite':
        from kognos.index import SqliteIndex
        from kognos.embeddings import HashEmbeddingProvider
        backend = SqliteIndex(str(tmp_path / 'index.sqlite'), embedding_provider=HashEmbeddingProvider(2))
    elif backend_kind == 'postgres':
        from kognos.adapters.postgres import PostgresAgeIndexBackend
        backend = PostgresAgeIndexBackend(connection=FakePostgresConnection())
    else:
        from kognos.adapters.neo4j import Neo4jIndexBackend
        backend = Neo4jIndexBackend(driver=FakeNeo4jDriver(), database='test')
    yield backend
    backend.close()


@pytest.mark.parametrize("backend_kind", ["sqlite", "postgres", "neo4j"])
def test_cross_backend_conformance(conformance_backend, tmp_path):
    b = conformance_backend
    for name, link, vector in [('a', 'related:: [[b]]', [1, 0]), ('b', 'related:: [[c]]', [.5, .5]), ('c', 'related:: [[a]]', [0, 1])]:
        b.index_note(_graph_note(tmp_path, name, link), embedding=vector, **({} if hasattr(b, 'conn') and b.__class__.__name__ == 'SqliteIndex' else {'model_signature': 'model'}))
    scope = CatalogFilter(collections=['policies'], zones=['advisory'], max_classification='internal')
    assert len(b.filter_catalog(scope)) == 3
    for empty in (CatalogFilter(collections=[]), CatalogFilter(zones=[])):
        assert not b.filter_catalog(empty) and not b.search_text('a', filters=empty) and not b.neighbours('a', filters=empty)
    signature = {} if b.__class__.__name__ == 'SqliteIndex' else {'model_signature': 'model'}
    assert [h.note_id for h in b.search_vector([1, 0], filters=scope, min_score=1, **signature)] == ['a']
    assert [h.note_id for h in b.search_vector([1, 0], filters=scope, **signature)] == ['a', 'b']
    for v in ([float('nan'), 0], [float('inf'), 0], [1]):
        with pytest.raises(ValueError): b.search_vector(v, **signature)
    if signature:
        with pytest.raises(ValueError): b.search_vector([1, 0], model_signature='wrong')
    assert [h.path for h in b.neighbours('a', depth=3, filters=scope, link_types=['related'])] == [['a', 'b'], ['a', 'b', 'c']]
    assert [h.note_id for h in b.neighbours('a', depth=1, direction='in', filters=scope)] == ['c']
    assert {h.note_id for h in b.neighbours('a', depth=1, direction='both', filters=scope)} == {'b', 'c'}
    assert not b.neighbours('a', filters=scope, link_types=['other'])
    for depth in (0, 6, True):
        with pytest.raises(ValueError): b.neighbours('a', depth=depth)
    assert b.remove_note('a') and not b.remove_note('a')
    assert b.rebuild_from_vault(tmp_path, **({'drop_vectors': True} if not signature else {})) == 3
    if hasattr(b, 'health'):
        assert b.health()['note_count'] == 3
    else:
        assert len(b.filter_catalog()) == 3
    if hasattr(b, 'driver'):
        assert any('$note_id' in q for q, _ in b.driver.calls)
        assert all("'related:: [[b]]'" not in q for q, _ in b.driver.calls)


@pytest.mark.parametrize("backend_kind", ["sqlite", "postgres", "neo4j"])
@pytest.mark.parametrize('changes', [
    {'classification': 'restricted'}, {'zones': '[other]'}, {'approval_status': 'draft'},
    {'valid_to': '2000-01-01'}, {'recorded_until': '2000-01-01'},
])
def test_cross_backend_scope_blocks_intermediate(conformance_backend, tmp_path, changes):
    b = conformance_backend
    b.index_note(_graph_note(tmp_path, 'a', '[[b]]'))
    b.index_note(_graph_note(tmp_path, 'b', '[[c]]', **changes))
    b.index_note(_graph_note(tmp_path, 'c'))
    scope = CatalogFilter(collections=['policies'], zones=['advisory'], max_classification='internal')
    assert not b.neighbours('a', depth=3, filters=scope)


@pytest.mark.parametrize("backend_kind", ["sqlite", "postgres", "neo4j"])
def test_cross_backend_temporal_and_text(conformance_backend, tmp_path):
    b = conformance_backend
    note = _graph_note(tmp_path, 'temporal', valid_from='2020-01-01', valid_to='2030-01-01', recorded_at='2021-01-01', recorded_until='2029-01-01')
    b.index_note(note)
    scope = CatalogFilter(collections=['policies'], zones=['advisory'], max_classification='internal', as_of_valid='2025-01-01', as_of_recorded='2025-01-01')
    assert len(b.filter_catalog(scope)) == 1
    assert b.search_text('temporal', filters=scope)
    scope.as_of_valid = '2030-01-01'
    assert not b.filter_catalog(scope)
    scope.as_of_valid = '2025-01-01'
    scope.as_of_recorded = '2029-01-01'
    assert not b.filter_catalog(scope)
