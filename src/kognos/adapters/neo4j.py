"""Optional Neo4j catalog and graph index."""
from __future__ import annotations

import json
import math
import random
import re
import time
from collections import deque
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from ..index import PARSER_VERSION, search_terms
from ..models import CLASSIFICATIONS, CatalogFilter, NeighbourHit, SearchHit, classification_at_most
from ..vault import _instant, extract_links, load_note, parse_front_matter, vault_paths, read_end_records, read_unconflicted_end_records, read_replaced_closures


# All values, including authorization parameters, are supplied separately to Cypher.
_SCOPE = """($collections IS NULL OR n.collection IN $collections)
AND ($zones IS NULL OR any(z IN n.zones WHERE z IN $zones))
AND n.classification IN $classifications AND n.approval_status IN $statuses
AND ($owner IS NULL OR n.owner = $owner)
AND ($ontology_class IS NULL OR n.ontology_class = $ontology_class)
AND (n.valid_from IS NULL OR datetime(replace(n.valid_from, ' ', 'T')) <= datetime($valid))
AND (n.valid_to IS NULL OR datetime($valid) < datetime(replace(n.valid_to, ' ', 'T')))
AND (n.recorded_at IS NULL OR datetime(replace(n.recorded_at, ' ', 'T')) <= datetime($recorded))
AND (n.recorded_until IS NULL OR datetime($recorded) < datetime(replace(n.recorded_until, ' ', 'T')))
AND (n.run_id IS NULL OR n.run_id = '' OR n.expires_at IS NOT NULL OR (n.source_ref IS NOT NULL AND n.source_ref <> '') OR (n.verifier IS NOT NULL AND n.verifier <> '') OR (n.knowledge_lead_approval IS NOT NULL AND n.knowledge_lead_approval <> ''))
AND NOT EXISTS { MATCH (c:KognosEndRecord {index_id: $index_id, note_id: n.note_id}) WHERE datetime($recorded) >= datetime(c.recorded_until) AND datetime($valid) >= datetime(c.valid_to) }
AND NOT EXISTS { MATCH (h:KognosEndHistory {index_id: $index_id, note_id: n.note_id}) WHERE datetime($recorded) >= datetime(h.recorded_until) AND datetime($valid) >= datetime(h.valid_to) }"""


class Neo4jIndexBackend:
    @staticmethod
    def _parses(note):
        try:
            parse_front_matter(note.get('raw_text') or '')
        except ValueError:
            return False
        return True

    @staticmethod
    def _unexpired(note):
        expiry = note.get('expires_at')
        if not expiry:
            return True
        try:
            return _instant(str(expiry).replace(' ', 'T')) > datetime.now(timezone.utc)
        except (ValueError, TypeError, OverflowError):
            return False

    def __init__(self, uri: str | None = None, auth: tuple[str, str] | None = None,
                 database: str | None = None, driver: Any | None = None,
                 embedder: Any | None = None, index_id: str = "kognos_default"):
        if not isinstance(index_id, str) or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_-]{0,62}", index_id): raise ValueError("Invalid index_id")
        self.index_id = index_id
        self._tx = None
        self._owned = driver is None
        if driver is None:
            try:
                import neo4j
            except ImportError as exc:
                raise ImportError("Neo4j adapter requires optional dependencies. Install with: pip install 'kognos[neo4j]'") from exc
            driver = neo4j.GraphDatabase.driver(uri, auth=auth)
        self.driver = driver
        self.database = database
        self.embedding_provider = embedder
        self.remote_max_classification = None
        self._ledger_error = None

    def _run(self, query, params=None):
        params = {**(params or {}), 'index_id': self.index_id}
        if self._tx is not None: return [dict(row) for row in self._tx.run(query, params)]
        with self.driver.session(database=self.database) as session:
            return [dict(row) for row in session.run(query, params)]

    def ensure_schema(self):
        self._run('CREATE CONSTRAINT kognos_note_identity IF NOT EXISTS FOR (n:KognosNote) REQUIRE (n.index_id, n.note_id) IS UNIQUE')
        self._run('CREATE CONSTRAINT kognos_section_identity IF NOT EXISTS FOR (s:KognosSection) REQUIRE (s.index_id, s.note_id, s.anchor) IS UNIQUE')
        self._run('CREATE CONSTRAINT kognos_meta_identity IF NOT EXISTS FOR (m:KognosMeta) REQUIRE (m.index_id, m.key) IS UNIQUE')
        self._run('DROP CONSTRAINT kognos_note_event_identity IF EXISTS')
        self._run('CREATE INDEX kognos_note_event_key IF NOT EXISTS FOR (e:KognosNoteEvent) ON (e.index_id, e.note_id, e.field)')
        self._run('CREATE INDEX kognos_end_history_note IF NOT EXISTS FOR (h:KognosEndHistory) ON (h.index_id, h.note_id)')

    def _transaction(self, action):
        for attempt in range(8):
            with self.driver.session(database=self.database) as session:
                tx = session.begin_transaction()
                self._tx = tx
                try:
                    result = action()
                    tx.commit()
                    return result
                except Exception as exc:
                    try:
                        tx.rollback()
                    except Exception:
                        pass  # The driver can raise here after a failed query; keep the original error.
                    retryable = getattr(exc, 'is_retryable', None)
                    if attempt == 7 or not (callable(retryable) and retryable()):
                        raise
                finally:
                    self._tx = None
            time.sleep(random.uniform(0, 0.05 * 2 ** attempt))

    @staticmethod
    def _vector(vector, dimensions=None):
        try:
            v = [float(x) for x in vector]
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError('Invalid vector') from exc
        if not v or not all(math.isfinite(x) for x in v) or (dimensions is not None and len(v) != dimensions):
            raise ValueError('Invalid vector dimensions or non-finite values')
        return v

    def _signature(self):
        p = self.embedding_provider
        return json.dumps([p.model_name, p.dimensions]) if p else None

    def _stored_vector_info(self):
        rows = self._run('MATCH (s:KognosSection {index_id: $index_id}) WHERE s.embedding IS NOT NULL RETURN size(s.embedding) AS dimensions, s.model_signature AS model_signature LIMIT 1')
        return (rows[0]['dimensions'], rows[0]['model_signature']) if rows else None

    def validate_embedding_provider(self):
        info = self._stored_vector_info()
        if info and (not self.embedding_provider or info != (self.embedding_provider.dimensions, self._signature())):
            raise ValueError('Stored vectors require the matching embedding provider and dimensions')

    def index_note(self, note, vectors=None, *, embedding=None, model_signature=None):
        if self._tx is None:
            return self._transaction(lambda: self.index_note(note, vectors, embedding=embedding, model_signature=model_signature))
        if embedding is not None:
            if vectors is not None: raise ValueError('Specify one vector input')
            vectors = embedding
        signature = model_signature if model_signature is not None else self._signature()
        if vectors is None and self.embedding_provider:
            p = self.embedding_provider
            allowed = [s for s in note.sections if (s.heading.strip() or s.body.strip()) and
                       (getattr(p, 'is_local', False) is True or (note.front_matter.approval_status == 'approved' and
                        self.remote_max_classification is not None and classification_at_most(s.classification, self.remote_max_classification)))]
            generated = p.embed_texts([(s.heading + '\n' + s.body).strip() for s in allowed]) if allowed else []
            if len(generated) != len(allowed): raise ValueError('Embedding provider returned invalid count')
            vectors = dict(zip((s.anchor for s in allowed), generated))
        if vectors is None: prepared = {}
        elif isinstance(vectors, dict): prepared = {a: self._vector(v) for a, v in vectors.items()}
        else:
            v = self._vector(vectors)
            prepared = {s.anchor: v for s in note.sections}
        if set(prepared) - {s.anchor for s in note.sections}: raise ValueError('Unknown section anchor')
        info = self._stored_vector_info()
        for v in prepared.values():
            if self.embedding_provider and len(v) != self.embedding_provider.dimensions: raise ValueError('Vector dimension mismatch')
            if info and (len(v), signature) != info: raise ValueError('Vector model signature or dimension mismatch')
            if len(v) != len(next(iter(prepared.values()))): raise ValueError('Vector dimension mismatch')
        f = note.front_matter
        fields = ('ontology_class', 'collection', 'classification', 'zones', 'owner', 'source_ref', 'approval_status', 'retention_date', 'supersedes', 'valid_from', 'valid_to', 'recorded_at', 'recorded_until', 'playbook_key', 'version', 'published_at')
        props = {k: getattr(f, k) for k in fields}
        for key in ('valid_from', 'valid_to', 'recorded_at', 'recorded_until', 'retention_date', 'published_at'):
            if props[key]: props[key] = _instant(props[key]).isoformat()
        if f.extra.get('expires_at'):
            props['expires_at'] = _instant(f.extra['expires_at']).isoformat()
        if f.extra.get('run_id'):
            props['run_id'] = f.extra['run_id']
        if f.extra.get('verifier'):
            props['verifier'] = f.extra['verifier']
        if f.extra.get('knowledge_lead_approval'):
            props['knowledge_lead_approval'] = f.extra['knowledge_lead_approval']
        props.update(index_id=self.index_id, note_id=note.note_id, path=str(note.path), title=f.title or note.note_id,
                     content_hash=note.content_hash, body=note.body, raw_text=note.raw_text, indexed=True)
        sections = [dict(index_id=self.index_id, position=i, note_id=note.note_id, anchor=s.anchor, heading=s.heading, level=s.level,
                         classification=s.classification, body=s.body, embedding=prepared.get(s.anchor),
                         model_signature=signature if s.anchor in prepared else None) for i, s in enumerate(note.sections)]
        edges = [(l.target, l.relation, s.anchor, s.classification) for s in note.sections for l in extract_links(s.body, note.note_id)]
        if f.supersedes:
            edges.extend((l.target, l.relation, '__preamble__', f.classification) for l in extract_links('', note.note_id, f.supersedes))
        edge_data = [dict(target=t, link_type=r, anchor=a, classification=c) for t, r, a, c in sorted(set(edges))]
        # One write query keeps replacing a note's sections and outgoing edges atomic.
        self._run('''MERGE (n:KognosNote {index_id: $index_id, note_id: $note_id}) SET n = $props
WITH n OPTIONAL MATCH (n)-[:HAS_SECTION]->(old:KognosSection {index_id: $index_id})
WITH n, collect(old) AS old_sections
FOREACH (s IN old_sections | DETACH DELETE s)
WITH n OPTIONAL MATCH (n)-[old_edge:LINKS_TO]->(:KognosNote {index_id: $index_id})
WITH n, collect(old_edge) AS old_edges
FOREACH (e IN old_edges | DELETE e)
WITH n
CALL { WITH n UNWIND $sections AS section MERGE (s:KognosSection {index_id: $index_id, note_id: section.note_id, anchor: section.anchor}) SET s = section MERGE (n)-[:HAS_SECTION]->(s) RETURN count(*) AS section_count }
CALL { WITH n UNWIND $edges AS edge MERGE (target:KognosNote {index_id: $index_id, note_id: edge.target}) MERGE (n)-[e:LINKS_TO {link_type: edge.link_type, anchor: edge.anchor}]->(target) SET e.classification = edge.classification RETURN count(*) AS edge_count }
RETURN n.note_id AS note_id''', dict(note_id=note.note_id, props=props, sections=sections, edges=edge_data))
        if f.ontology_class == 'Signal':
            self._record_note_events(self.get_note(note.note_id))

    def remove_note(self, note_id):
        rows = self._run('''MATCH (n:KognosNote {index_id: $index_id, note_id: $note_id})
WITH n, coalesce(n.indexed, false) AS existed
OPTIONAL MATCH (n)-[:HAS_SECTION]->(s:KognosSection {index_id: $index_id})
WITH n, existed, collect(s) AS sections
FOREACH (s IN sections | DETACH DELETE s)
WITH n, existed OPTIONAL MATCH (n)-[e:LINKS_TO]->(:KognosNote {index_id: $index_id})
WITH n, existed, collect(e) AS edges FOREACH (e IN edges | DELETE e)
SET n = {index_id: $index_id, note_id: $note_id, indexed: false} RETURN existed''', {'note_id': note_id})
        return bool(rows and rows[0]['existed'])

    @staticmethod
    def _params(filters):
        f = filters or CatalogFilter()
        ceiling = CLASSIFICATIONS.index(f.max_classification)
        now = datetime.now(timezone.utc)
        return dict(collections=f.collections, zones=f.zones, classifications=list(CLASSIFICATIONS[:ceiling+1]),
                    statuses=f.approval_statuses if f.approval_statuses is not None else (['approved', 'draft', 'in_review'] if f.allow_drafts else ['approved']),
                    owner=f.owner, ontology_class=f.ontology_class,
                    valid=_instant(f.as_of_valid).isoformat() if f.as_of_valid else now.isoformat(),
                    recorded=_instant(f.as_of_recorded).isoformat() if f.as_of_recorded else now.isoformat())

    def filter_catalog(self, filters=None, *, limit=100):
        p = self._params(filters)
        if p['collections'] == [] or p['zones'] == [] or limit <= 0: return []
        p['limit'] = limit
        rows = self._run('MATCH (n:KognosNote {index_id: $index_id}) WHERE n.indexed = true AND ' + _SCOPE + ' RETURN properties(n) AS note, n.expires_at AS expires_at ORDER BY n.note_id', p)
        # Neo4j 5.26 can return true for expires_at inside properties(n) after an IS NOT NULL test.
        rows = [{'note': {**r['note'], 'expires_at': r.get('expires_at')} if r.get('expires_at') else r['note']} for r in rows]
        rows = [row for row in rows if self._unexpired(row['note']) and self._parses(row['note'])][:limit]
        defaults = dict.fromkeys(('valid_from', 'valid_to', 'recorded_at', 'recorded_until',
                                  'retention_date', 'source_ref', 'supersedes', 'content_hash',
                                  'playbook_key', 'version', 'published_at', 'owner',
                                  'ontology_class', 'collection', 'classification', 'approval_status', 'path', 'title', 'body', 'raw_text'))
        return [{**defaults, 'zones': [], **dict(r['note'])} for r in rows]

    def search_text(self, query, filters=None, limit=10):
        p = self._params(filters)
        if not query.strip() or limit <= 0 or p['collections'] == [] or p['zones'] == []: return []
        p.update(terms=search_terms(query.lower()), limit=limit)
        rows = self._run('''MATCH (n:KognosNote {index_id: $index_id})-[:HAS_SECTION]->(s:KognosSection {index_id: $index_id}) WHERE n.indexed = true AND ''' + _SCOPE + '''
AND s.classification IN $classifications AND any(term IN $terms WHERE toLower(coalesce(n.title, '') + ' ' + coalesce(s.heading, '') + ' ' + coalesce(s.body, '')) CONTAINS term)
RETURN n.note_id AS note_id, n.path AS path, s.anchor AS anchor, n.title AS title, s.classification AS classification, n.content_hash AS content_hash, s.body AS body, n.expires_at AS expires_at, n.raw_text AS raw_text, reduce(score = 0, term IN $terms | score + size(split(toLower(coalesce(n.title, '') + ' ' + coalesce(s.heading, '') + ' ' + coalesce(s.body, '')), term)) - 1) * 1.0 AS score ORDER BY score DESC, note_id, anchor''', p)
        return [SearchHit(**{k: v for k, v in r.items() if k not in ('expires_at', 'raw_text')}) for r in rows if self._unexpired(r) and self._parses(r)][:limit]

    def search_vector(self, vector, filters=None, limit=10, min_score=0.0, model_signature=None):
        if not math.isfinite(min_score): raise ValueError('Invalid minimum score')
        info = self._stored_vector_info()
        v = self._vector(vector, info[0] if info else (self.embedding_provider.dimensions if self.embedding_provider else None))
        signature = model_signature if model_signature is not None else self._signature()
        if info and signature != info[1]: raise ValueError('Vector model signature mismatch')
        p = self._params(filters)
        if limit <= 0 or not any(v) or p['collections'] == [] or p['zones'] == []: return []
        p.update(vector=v, min_score=min_score, limit=limit)
        rows = self._run('''MATCH (n:KognosNote {index_id: $index_id})-[:HAS_SECTION]->(s:KognosSection {index_id: $index_id}) WHERE n.indexed = true AND ''' + _SCOPE + '''
AND s.classification IN $classifications AND s.embedding IS NOT NULL
WITH n, s, reduce(dot = 0.0, i IN range(0, size($vector)-1) | dot + $vector[i] * s.embedding[i]) AS dot,
reduce(a = 0.0, x IN $vector | a + x*x) AS qnorm, reduce(a = 0.0, x IN s.embedding | a + x*x) AS snorm
WHERE qnorm > 0 AND snorm > 0
WITH n, s, dot / sqrt(qnorm * snorm) AS score WHERE score > 0 AND score >= $min_score
RETURN n.note_id AS note_id, n.path AS path, s.anchor AS anchor, n.title AS title, s.classification AS classification, n.content_hash AS content_hash, s.body AS body, n.expires_at AS expires_at, n.raw_text AS raw_text, score ORDER BY score DESC, note_id, anchor''', p)
        return [SearchHit(**{k: v for k, v in r.items() if k not in ('expires_at', 'raw_text')}) for r in rows if self._unexpired(r) and self._parses(r)][:limit]

    def neighbours(self, note_id, max_hops=1, depth=None, filters=None, direction='out', link_types=None, relation=None):
        if relation is not None:
            selected = {link_types} if isinstance(link_types, str) else set(link_types) if link_types is not None else None
            link_types = [relation] if selected is None or relation in selected else []
        if isinstance(link_types, str): link_types = [link_types]
        hops = max_hops if depth is None else depth
        if not isinstance(hops, int) or isinstance(hops, bool) or not 1 <= hops <= 5 or direction not in ('out', 'in', 'both'): raise ValueError('Invalid traversal parameters')
        p = self._params(filters if filters is not None else CatalogFilter(max_classification='public'))
        if p['collections'] == [] or p['zones'] == []: return []
        p.update(note_id=note_id, link_types=link_types)
        # Fetch only authorized endpoints and edges; breadth-first traversal enforces
        # cycle safety and the depth bound without interpolating path lengths.
        rows = self._run('''MATCH (n:KognosNote {index_id: $index_id})-[e:LINKS_TO]->(m:KognosNote {index_id: $index_id}) WHERE n.indexed = true AND ''' + _SCOPE + '''
AND e.classification IN $classifications AND ($link_types IS NULL OR e.link_type IN $link_types)
WITH n, e, m MATCH (n2:KognosNote {index_id: $index_id}) WHERE n2 = m AND n2.indexed = true AND ''' + _SCOPE.replace('n.', 'n2.') + '''
RETURN properties(n) AS source, properties(n2) AS target, properties(e) AS edge, n.expires_at AS source_expiry, n2.expires_at AS target_expiry ORDER BY n.note_id, n2.note_id, e.link_type, e.anchor''', p)
        arcs = {}
        for row in rows:
            source, target, edge = row['source'], row['target'], row['edge']
            if not self._unexpired({'expires_at': row.get('source_expiry') or source.get('expires_at')}) or not self._unexpired({'expires_at': row.get('target_expiry') or target.get('expires_at')}):
                continue
            if not (self._parses(source) and self._parses(target)):
                continue  # As the catalogue does: a note this version cannot read is not served.
            e = dict(source_id=source['note_id'], target_id=target['note_id'], relation=edge['link_type'], classification=edge['classification'], anchor=edge['anchor'])
            if direction in ('out', 'both'): arcs.setdefault(source['note_id'], []).append((target['note_id'], e, source))
            if direction in ('in', 'both'): arcs.setdefault(target['note_id'], []).append((source['note_id'], e, source))
        queue = deque([(note_id, [note_id], [], [])]); seen = {note_id}; result = []
        while queue:
            node, path, edges, citations = queue.popleft()
            if len(edges) >= hops: continue
            for target, edge, source in sorted(arcs.get(node, []), key=lambda x: (x[0], x[1]['relation'], x[1]['anchor'] or '')):
                if target in path: continue
                first_visit = target not in seen
                seen.add(target)
                newpath, newedges = path + [target], edges + [edge]
                front = edge['relation'] == 'supersedes' and edge['anchor'] == '__preamble__'
                citation = {k: source.get(k) for k in ('note_id', 'path', 'title', 'content_hash', 'source_ref', 'approval_status', 'valid_from', 'valid_to', 'recorded_at', 'recorded_until')}
                citation.update(section_anchor=None if front else edge['anchor'], source_kind='front_matter' if front else 'section', classification=edge['classification'])
                newcitations = citations + [citation]
                result.append(NeighbourHit(target, node, edge['relation'], len(newedges), newpath, newedges, newcitations))
                if first_visit: queue.append((target, newpath, newedges, newcitations))
        return result

    def rebuild_from_vault(self, vault_path):
        try:
            return self._rebuild_from_vault(vault_path)
        except Exception as exc:
            self._ledger_error = str(exc)
            self._run('MERGE (m:KognosMeta {index_id: $index_id, key: $key}) SET m.value = $value', {'key': 'ledger_error', 'value': str(exc)})
            raise

    def _rebuild_from_vault(self, vault_path):
        root = Path(vault_path).resolve()
        if not root.is_dir(): raise ValueError('Vault root must be an existing directory')
        records = self._validated_ledger(root, accept_vault=True)
        def rebuild():
            self._lock_closures()
            notes = [load_note(path, root) for path in vault_paths(root)]
            records = read_end_records(root)  # Under the lock, so none recorded meanwhile is dropped.
            self._run('MATCH (s:KognosSection {index_id: $index_id}) DETACH DELETE s')
            self._run('MATCH (n:KognosNote {index_id: $index_id}) DETACH DELETE n')
            for note in notes: self.index_note(note)
            self.sync_end_records(records)
            self.sync_closure_history(read_replaced_closures(root))
            for event in records:
                self._emit_closure_signal(event)
            self._run('MERGE (m:KognosMeta {index_id: $index_id, key: $key}) SET m.value = $value', {'key': 'vault_root', 'value': str(root)})
            return len(notes)
        return self._transaction(rebuild)

    def health(self):
        rows = self._run('''CALL { MATCH (n:KognosNote {index_id: $index_id}) WHERE n.indexed = true RETURN count(n) AS note_count }
CALL { MATCH (s:KognosSection {index_id: $index_id}) RETURN count(s) AS section_count, count(s.embedding) AS vector_count }
CALL { MATCH (:KognosNote {index_id: $index_id})-[e:LINKS_TO]->(:KognosNote {index_id: $index_id}) RETURN count(e) AS edge_count }
RETURN note_count, section_count, edge_count, vector_count''')
        return dict(backend='neo4j', status='ok', **rows[0])

    @staticmethod
    def _note_defaults(note):
        fields = ('valid_from valid_to recorded_at recorded_until supersedes retention_date source_ref content_hash playbook_key version published_at owner title ontology_class collection classification approval_status body raw_text path').split()
        return {**dict.fromkeys(fields), 'zones': [], **dict(note)}

    def get_note(self, note_id):
        rows = self._run('MATCH (n:KognosNote {index_id: $index_id, note_id: $note_id}) WHERE n.indexed = true RETURN properties(n) AS item', {'note_id': note_id})
        return self._note_defaults(rows[0]['item']) if rows else None

    def get_sections(self, note_id, anchor=None):
        rows = self._run('MATCH (s:KognosSection {index_id: $index_id, note_id: $note_id}) WHERE $anchor IS NULL OR s.anchor = $anchor RETURN properties(s) AS item ORDER BY s.position', {'note_id': note_id, 'anchor': anchor})
        return [dict(r['item']) for r in rows]

    def sync_note_events(self):
        for note in self.list_signal_notes():
            self._record_note_events(note)

    def _record_note_events(self, note):
        from kognos.vault import current_note_events
        scope = json.dumps([note.get('collection'), sorted(note.get('zones') or []), note.get('classification'), note.get('approval_status')], separators=(',', ':'))
        events = [{**event, 'timestamp': _instant(event['timestamp']).isoformat(), 'scope': scope} for event in current_note_events([note], include_future=True)]
        if not events:
            return
        # The metadata write locks the sequence for the whole transaction.
        self._run('''MERGE (m:KognosMeta {index_id: $index_id, key: 'note_event_seq'})
SET m.value = coalesce(toInteger(m.value), 0)
WITH m UNWIND $events AS event
OPTIONAL MATCH (old:KognosNoteEvent {index_id: $index_id, note_id: event.note_id, field: event.field, timestamp: event.timestamp})
WITH m, event, old ORDER BY old.seq DESC
WITH m, event, head(collect(old)) AS prior
FOREACH (_ IN CASE WHEN prior IS NOT NULL AND prior.scope IS NULL THEN [1] ELSE [] END | SET prior.scope = event.scope)
FOREACH (_ IN CASE WHEN prior IS NULL OR prior.scope <> event.scope THEN [1] ELSE [] END |
  SET m.value = m.value + 1
  CREATE (:KognosNoteEvent {index_id: $index_id, note_id: event.note_id, field: event.field, timestamp: event.timestamp, scope: event.scope, seq: m.value}))
RETURN count(event) AS count''', {'events': events})

    def list_note_events(self, after=0):
        return self._run('MATCH (e:KognosNoteEvent {index_id: $index_id}) WHERE e.seq > $after RETURN e.seq AS seq, e.note_id AS note_id, e.field AS field, e.timestamp AS timestamp, e.scope AS scope ORDER BY e.seq', {'after': after})

    def list_signal_notes(self):
        rows = self._run("MATCH (n:KognosNote {index_id: $index_id}) WHERE n.indexed = true AND n.ontology_class = 'Signal' RETURN properties(n) AS item ORDER BY n.note_id")
        return [self._note_defaults(r['item']) for r in rows]

    def list_signals(self, after_id=0, limit=50):
        rows = self._run('MATCH (s:KognosSignal {index_id: $index_id}) WHERE s.id > $after_id RETURN properties(s) AS item ORDER BY s.id LIMIT $limit', {'after_id': after_id, 'limit': limit})
        from kognos.signals import unpack_signal
        return [unpack_signal({**r['item'], 'payload': json.loads(r['item']['payload'])}) for r in rows]

    def emit_signal(self, caller, event_type, payload, collection, zones, classification="internal", approval_status="approved", occurred_at=None):
        from kognos.signals import emit_signal
        return emit_signal(self, caller, event_type, payload, collection, zones, classification, approval_status, occurred_at)

    def record_signal(self, event_type, payload):
        from kognos.signals import assert_recordable_signal
        assert_recordable_signal(event_type, payload)
        rows = self._run('''MERGE (m:KognosMeta {index_id: $index_id, key: 'signal_sequence'})
ON CREATE SET m.value = 0 SET m.value = m.value + 1
CREATE (s:KognosSignal {index_id: $index_id, id: m.value, event_type: $event_type, payload: $payload, created_at: $created_at}) RETURN s.id AS id''', {'event_type': event_type, 'payload': json.dumps(payload), 'created_at': datetime.now(timezone.utc).isoformat()})
        return rows[0]['id']

    def record_proposal(self, proposal_id, kind, payload, submitted_by, status='pending'):
        if status != 'pending': raise ValueError('The proposals table only supports pending proposals')
        item = dict(proposal_id=proposal_id, kind=kind, payload=payload, submitted_by=submitted_by, status=status, created_at=datetime.now(timezone.utc).isoformat())
        self._run('CREATE (p:KognosProposal {index_id: $index_id, proposal_id: $proposal_id, kind: $kind, payload: $payload, submitted_by: $submitted_by, status: $status, created_at: $created_at}) RETURN p.proposal_id AS id', {**item, 'payload': json.dumps(payload)})
        return item

    def _validated_ledger(self, root, *, accept_vault=False):
        try:
            records = read_end_records(root) if accept_vault else read_unconflicted_end_records(root, self.get_end_record)
        except Exception as exc:
            self._ledger_error = str(exc)
            self._run('MERGE (m:KognosMeta {index_id: $index_id, key: $key}) SET m.value = $value', {'key': 'ledger_error', 'value': str(exc)})
            raise ValueError('Invalid closure ledger') from exc
        self._ledger_error = None
        self._run('MATCH (m:KognosMeta {index_id: $index_id, key: $key}) DELETE m', {'key': 'ledger_error'})
        return records

    def get_vault_root(self):
        rows = self._run('MATCH (m:KognosMeta {index_id: $index_id, key: $key}) RETURN m.value AS value', {'key': 'vault_root'})
        return rows[0]['value'] if rows else None

    def mark_proposal_applied(self, proposal_id):
        row = self.get_proposal(proposal_id)
        if not row:
            raise ValueError('Proposal unavailable')
        payload = {**row['payload'], '_applied': True}
        self._run('MATCH (p:KognosProposal {index_id: $index_id, proposal_id: $proposal_id}) SET p.payload = $payload', {'proposal_id': proposal_id, 'payload': json.dumps(payload)})

    def get_proposal(self, proposal_id):
        rows = self._run('MATCH (p:KognosProposal {index_id: $index_id, proposal_id: $proposal_id}) RETURN properties(p) AS item', {'proposal_id': proposal_id})
        if not rows: return None
        item = dict(rows[0]['item'])
        item['payload'] = json.loads(item['payload'])
        return item

    def replace_end_record(self, event):
        def write():
            self._lock_closures()
            replaced = self.get_end_record(event['note_id'])
            if replaced:
                self._keep_closure(event['note_id'], replaced)
            stored = {**event, 'valid_to': _instant(event['valid_to']).isoformat(), 'recorded_until': _instant(event['recorded_until']).isoformat()}
            self._run('MATCH (e:KognosEndRecord {index_id: $index_id, note_id: $note_id}) SET e.valid_to = $valid_to, e.recorded_until = $recorded_until, e.event_json = $event_json', {**stored, 'event_json': json.dumps(event)})
            self._emit_closure_signal(event)
        return self._transaction(write)

    def get_end_record(self, note_id):
        rows = self._run('MATCH (e:KognosEndRecord {index_id: $index_id, note_id: $note_id}) RETURN e.event_json AS event_json', {'note_id': note_id})
        return json.loads(rows[0]['event_json']) if rows else None

    def _keep_closure(self, note_id, event):
        stored = {key: _instant(event[key]).isoformat() for key in ('valid_to', 'recorded_until')}
        self._run('CREATE (h:KognosEndHistory {index_id: $index_id, note_id: $note_id, valid_to: $valid_to, recorded_until: $recorded_until})', {'note_id': note_id, **stored})

    def sync_closure_history(self, history):
        self._run('MATCH (h:KognosEndHistory {index_id: $index_id}) DELETE h')
        for note_id, events in history.items():
            for event in events:
                self._keep_closure(note_id, event)

    def sync_end_records(self, records):
        self._run('MATCH (e:KognosEndRecord {index_id: $index_id}) DELETE e')
        for event in records:
            stored = {**event, 'valid_to': _instant(event['valid_to']).isoformat(), 'recorded_until': _instant(event['recorded_until']).isoformat()}
            self._run('CREATE (e:KognosEndRecord {index_id: $index_id, note_id: $note_id, valid_to: $valid_to, recorded_until: $recorded_until, event_json: $event_json})', {**stored, 'event_json': json.dumps(event)})

    def _lock_closures(self):
        # Writing the node locks it until the transaction ends, so a sync and a closure take turns.
        self._run('MERGE (m:KognosMeta {index_id: $index_id, key: $key}) SET m.value = $value', {'key': 'closure_lock', 'value': 'held'})

    def record_end_record(self, event, replacement=None):
        def write():
            self._lock_closures()
            if self.get_end_record(event['note_id']): raise ValueError('Note is already closed')
            stored = {**event, 'valid_to': _instant(event['valid_to']).isoformat(), 'recorded_until': _instant(event['recorded_until']).isoformat()}
            self._run('CREATE (e:KognosEndRecord {index_id: $index_id, note_id: $note_id, valid_to: $valid_to, recorded_until: $recorded_until, event_json: $event_json})', {**stored, 'event_json': json.dumps(event)})
            if replacement is not None:
                self.validate_embedding_provider()
                self.index_note(replacement)
            payload = {'_kognos_signal': {k:event[k] for k in ('collection','zones','classification','approval_status','occurred_at')}, 'data':event}
            self.record_signal('superseded' if replacement else 'ended', payload)
        return self._transaction(write)

    def stats(self):
        result = self.health()
        rows = self._run('MATCH (m:KognosMeta {index_id: $index_id}) RETURN m.key AS key, m.value AS value')
        meta = {r['key']: r['value'] for r in rows}
        summary = json.loads(meta['last_sync_summary']) if meta.get('last_sync_summary') else None
        try: self.validate_embedding_provider()
        except ValueError: result['status'] = 'degraded'
        if self._ledger_error or meta.get('ledger_error') or (summary and summary.get('failed')): result['status'] = 'degraded'
        result.update(fts5_available=False, backend_name='neo4j', last_indexed_at=meta.get('last_indexed_at'), last_sync_summary={k: len(v) if isinstance(v, list) else v for k, v in summary.items()} if summary else None)
        return result

    def sync_vault(self, vault_root):
        root = Path(vault_root).resolve()
        if not root.is_dir(): raise ValueError('Vault root must be an existing directory')
        try:
            records = self._validated_ledger(root)
            ledger_conflict = False
        except ValueError:
            records = []
            ledger_conflict = True
        start = time.perf_counter()
        conflicted = ledger_conflict
        def sync():
            nonlocal records, ledger_conflict
            ledger_conflict = conflicted  # A retried transaction must record its own finding again.
            if not conflicted:
                self._ledger_error = None
            self._lock_closures()
            if not ledger_conflict:
                try:  # Read and check again under the lock, so no committed closure is dropped or replaced.
                    records = read_unconflicted_end_records(root, self.get_end_record)
                    replaced = read_replaced_closures(root)
                    # An overlapping sync may have reported a conflict that is gone now.
                    self._run('MATCH (m:KognosMeta {index_id: $index_id, key: $key}) DELETE m', {'key': 'ledger_error'})
                except ValueError as exc:
                    records, ledger_conflict, self._ledger_error = [], True, str(exc)
                    self._run('MERGE (m:KognosMeta {index_id: $index_id, key: $key}) SET m.value = $value', {'key': 'ledger_error', 'value': str(exc)})
            rows = self._run('MATCH (m:KognosMeta {index_id: $index_id}) RETURN m.key AS key, m.value AS value')
            meta = {r['key']: r['value'] for r in rows}
            if meta.get('vault_root') and meta['vault_root'] != str(root): raise ValueError('Index belongs to a different vault; rebuild it first')
            self.validate_embedding_provider()
            if not ledger_conflict:
                known = {row['note_id'] for row in self._run('MATCH (e:KognosEndRecord {index_id: $index_id}) RETURN e.note_id AS note_id')}
                self.sync_end_records(records)
                self.sync_closure_history(replaced)
            rows = self._run('MATCH (n:KognosNote {index_id: $index_id}) WHERE n.indexed = true RETURN n.note_id AS note_id, n.content_hash AS content_hash')
            existing = {r['note_id']: r['content_hash'] for r in rows}
            paths = {p.relative_to(root).with_suffix('').as_posix(): p for p in vault_paths(root)}
            summary = dict(added=0, updated=0, removed=0, unchanged=0, failed=[])
            for note_id in sorted(existing.keys() - paths.keys()):
                self.remove_note(note_id); summary['removed'] += 1
            for note_id, path in paths.items():
                if ledger_conflict:
                    try:
                        note = load_note(path, root)
                        changed = note_id in existing and existing.get(note_id) != note.content_hash
                    except Exception:
                        changed = note_id in existing
                    if changed:
                        self.remove_note(note_id)
                        summary['removed'] += 1
                    else:
                        summary['unchanged'] += 1
                    continue
                try:
                    note = load_note(path, root)
                except Exception as exc:
                    self.remove_note(note_id)
                    summary['failed'].append({'path': path.relative_to(root).as_posix(), 'error': str(exc)})
                    continue
                if existing.get(note_id) == note.content_hash and meta.get('parser_version') == PARSER_VERSION: summary['unchanged'] += 1
                else:
                    self.index_note(note); summary['updated' if note_id in existing else 'added'] += 1
            if not ledger_conflict:
                from kognos.signals import closure_signals_by_note
                closures = closure_signals_by_note(self.list_signals(0, 2**31-1)) if records else {}
                for event in records:
                    self._emit_closure_signal(event, closures)
            summary['duration_ms'] = round((time.perf_counter() - start) * 1000, 3)
            meta_rows = [('vault_root', str(root)), ('last_indexed_at', datetime.now(timezone.utc).isoformat()), ('last_sync_summary', json.dumps(summary))]
            if not ledger_conflict:
                meta_rows.append(('parser_version', PARSER_VERSION))
            for key, value in meta_rows:
                self._run('MERGE (m:KognosMeta {index_id: $index_id, key: $key}) SET m.value = $value', {'key': key, 'value': value})
            self.sync_note_events()
            return summary
        summary = self._transaction(sync)
        if ledger_conflict:
            raise ValueError('Invalid closure ledger')
        return summary

    def _emit_closure_signal(self, event, closures=None):
        from kognos.signals import closure_signals_by_note, announces
        note = self.get_note(event['note_id']) or {}
        envelope = {k: event.get(k) or note.get(k) for k in ('collection', 'zones', 'classification', 'approval_status', 'occurred_at')}
        if not envelope.get('occurred_at'):
            envelope['occurred_at'] = event.get('recorded_until')
        envelope['approval_status'] = envelope.get('approval_status') or 'approved'
        payload = {'_kognos_signal': envelope, 'data': event}
        if closures is None:
            closures = closure_signals_by_note(self.list_signals(0, 2**31-1))
        row = closures.get(event['note_id'])
        if row and announces(row, event):
            if not row.get('collection') and envelope.get('collection'):
                self._run('MATCH (s:KognosSignal {index_id: $index_id, id: $id}) SET s.payload = $payload', {'id': row['id'], 'payload': json.dumps(payload)})
            return
        self.record_signal('superseded' if event.get('superseding_note_id') else 'ended', payload)

    incremental_index = sync_vault

    def close(self):
        if self._owned: self.driver.close()
