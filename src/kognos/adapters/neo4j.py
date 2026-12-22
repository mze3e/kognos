"""Optional Neo4j catalog and graph index."""
from __future__ import annotations

import json
import math
from collections import deque
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from ..models import CLASSIFICATIONS, CatalogFilter, NeighbourHit, SearchHit, classification_at_most
from ..vault import _instant, extract_links, load_note, vault_paths


# All values, including authorization parameters, are supplied separately to Cypher.
_SCOPE = """($collections IS NULL OR n.collection IN $collections)
AND ($zones IS NULL OR any(z IN n.zones WHERE z IN $zones))
AND n.classification IN $classifications AND n.approval_status IN $statuses
AND ($owner IS NULL OR n.owner = $owner)
AND ($ontology_class IS NULL OR n.ontology_class = $ontology_class)
AND (n.valid_from IS NULL OR datetime(n.valid_from) <= datetime($valid))
AND (n.valid_to IS NULL OR datetime($valid) < datetime(n.valid_to))
AND (n.recorded_at IS NULL OR datetime(n.recorded_at) <= datetime($recorded))
AND (n.recorded_until IS NULL OR datetime($recorded) < datetime(n.recorded_until))"""


class Neo4jIndexBackend:
    def __init__(self, uri: str | None = None, auth: tuple[str, str] | None = None,
                 database: str | None = None, driver: Any | None = None,
                 embedder: Any | None = None):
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

    def _run(self, query, params=None):
        with self.driver.session(database=self.database) as session:
            return [dict(row) for row in session.run(query, params or {})]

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
        rows = self._run('MATCH (s:Section) WHERE s.embedding IS NOT NULL RETURN size(s.embedding) AS dimensions, s.model_signature AS model_signature LIMIT 1')
        return (rows[0]['dimensions'], rows[0]['model_signature']) if rows else None

    def validate_embedding_provider(self):
        info = self._stored_vector_info()
        if info and (not self.embedding_provider or info != (self.embedding_provider.dimensions, self._signature())):
            raise ValueError('Stored vectors require the matching embedding provider and dimensions')

    def index_note(self, note, vectors=None, *, embedding=None, model_signature=None):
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
        props.update(note_id=note.note_id, path=str(note.path), title=f.title or note.note_id,
                     content_hash=note.content_hash, body=note.body, raw_text=note.raw_text, indexed=True)
        sections = [dict(note_id=note.note_id, anchor=s.anchor, heading=s.heading, level=s.level,
                         classification=s.classification, body=s.body, embedding=prepared.get(s.anchor),
                         model_signature=signature if s.anchor in prepared else None) for s in note.sections]
        edges = [(l.target, l.relation, s.anchor, s.classification) for s in note.sections for l in extract_links(s.body, note.note_id)]
        if f.supersedes:
            edges.extend((l.target, l.relation, '__preamble__', f.classification) for l in extract_links('', note.note_id, f.supersedes))
        edge_data = [dict(target=t, link_type=r, anchor=a, classification=c) for t, r, a, c in sorted(set(edges))]
        # One write query keeps replacing a note's sections and outgoing edges atomic.
        self._run('''MERGE (n:Note {note_id: $note_id}) SET n = $props
WITH n OPTIONAL MATCH (n)-[:HAS_SECTION]->(old:Section)
WITH n, collect(old) AS old_sections
FOREACH (s IN old_sections | DETACH DELETE s)
WITH n OPTIONAL MATCH (n)-[old_edge:LINKS_TO]->()
WITH n, collect(old_edge) AS old_edges
FOREACH (e IN old_edges | DELETE e)
WITH n
CALL { WITH n UNWIND $sections AS section MERGE (s:Section {note_id: section.note_id, anchor: section.anchor}) SET s = section MERGE (n)-[:HAS_SECTION]->(s) RETURN count(*) AS section_count }
CALL { WITH n UNWIND $edges AS edge MERGE (target:Note {note_id: edge.target}) MERGE (n)-[e:LINKS_TO {link_type: edge.link_type, anchor: edge.anchor}]->(target) SET e.classification = edge.classification RETURN count(*) AS edge_count }
RETURN n.note_id AS note_id''', dict(note_id=note.note_id, props=props, sections=sections, edges=edge_data))

    def remove_note(self, note_id):
        rows = self._run('''MATCH (n:Note {note_id: $note_id})
WITH n, coalesce(n.indexed, false) AS existed
OPTIONAL MATCH (n)-[:HAS_SECTION]->(s:Section)
DETACH DELETE n, s RETURN existed''', {'note_id': note_id})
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
        rows = self._run('MATCH (n:Note) WHERE n.indexed = true AND ' + _SCOPE + ' RETURN properties(n) AS note ORDER BY n.note_id LIMIT $limit', p)
        return [dict(r['note']) for r in rows]

    def search_text(self, query, filters=None, limit=10):
        p = self._params(filters)
        if not query.strip() or limit <= 0 or p['collections'] == [] or p['zones'] == []: return []
        p.update(terms=query.lower().split(), limit=limit)
        rows = self._run('''MATCH (n:Note)-[:HAS_SECTION]->(s:Section) WHERE n.indexed = true AND ''' + _SCOPE + '''
AND s.classification IN $classifications AND all(term IN $terms WHERE toLower(coalesce(n.title, '') + ' ' + coalesce(s.heading, '') + ' ' + coalesce(s.body, '')) CONTAINS term)
RETURN n.note_id AS note_id, n.path AS path, s.anchor AS anchor, n.title AS title, s.classification AS classification, n.content_hash AS content_hash, s.body AS body, 1.0 AS score ORDER BY score DESC, note_id, anchor LIMIT $limit''', p)
        return [SearchHit(**r) for r in rows]

    def search_vector(self, vector, filters=None, limit=10, min_score=0.0, model_signature=None):
        if not math.isfinite(min_score): raise ValueError('Invalid minimum score')
        info = self._stored_vector_info()
        v = self._vector(vector, info[0] if info else (self.embedding_provider.dimensions if self.embedding_provider else None))
        signature = model_signature if model_signature is not None else self._signature()
        if info and signature != info[1]: raise ValueError('Vector model signature mismatch')
        p = self._params(filters)
        if limit <= 0 or not any(v) or p['collections'] == [] or p['zones'] == []: return []
        p.update(vector=v, min_score=min_score, limit=limit)
        rows = self._run('''MATCH (n:Note)-[:HAS_SECTION]->(s:Section) WHERE n.indexed = true AND ''' + _SCOPE + '''
AND s.classification IN $classifications AND s.embedding IS NOT NULL
WITH n, s, reduce(dot = 0.0, i IN range(0, size($vector)-1) | dot + $vector[i] * s.embedding[i]) AS dot,
reduce(a = 0.0, x IN $vector | a + x*x) AS qnorm, reduce(a = 0.0, x IN s.embedding | a + x*x) AS snorm
WHERE qnorm > 0 AND snorm > 0
WITH n, s, dot / sqrt(qnorm * snorm) AS score WHERE score > 0 AND score >= $min_score
RETURN n.note_id AS note_id, n.path AS path, s.anchor AS anchor, n.title AS title, s.classification AS classification, n.content_hash AS content_hash, s.body AS body, score ORDER BY score DESC, note_id, anchor LIMIT $limit''', p)
        return [SearchHit(**r) for r in rows]

    def neighbours(self, note_id, max_hops=1, depth=None, filters=None, direction='out', link_types=None):
        hops = max_hops if depth is None else depth
        if not isinstance(hops, int) or isinstance(hops, bool) or not 1 <= hops <= 5 or direction not in ('out', 'in', 'both'): raise ValueError('Invalid traversal parameters')
        p = self._params(filters)
        if p['collections'] == [] or p['zones'] == []: return []
        p.update(note_id=note_id, link_types=link_types)
        # Fetch only authorized endpoints and edges; breadth-first traversal enforces
        # cycle safety and the depth bound without interpolating path lengths.
        rows = self._run('''MATCH (n:Note)-[e:LINKS_TO]->(m:Note) WHERE n.indexed = true AND ''' + _SCOPE + '''
AND e.classification IN $classifications AND ($link_types IS NULL OR e.link_type IN $link_types)
WITH n, e, m MATCH (n2:Note) WHERE n2 = m AND n2.indexed = true AND ''' + _SCOPE.replace('n.', 'n2.') + '''
RETURN properties(n) AS source, properties(n2) AS target, properties(e) AS edge ORDER BY n.note_id, n2.note_id, e.link_type, e.anchor''', p)
        arcs = {}
        for row in rows:
            source, target, edge = row['source'], row['target'], row['edge']
            e = dict(source_id=source['note_id'], target_id=target['note_id'], relation=edge['link_type'], classification=edge['classification'], anchor=edge['anchor'])
            if direction in ('out', 'both'): arcs.setdefault(source['note_id'], []).append((target['note_id'], e, source))
            if direction in ('in', 'both'): arcs.setdefault(target['note_id'], []).append((source['note_id'], e, source))
        queue = deque([(note_id, [note_id], [], [])]); seen = {note_id}; result = []
        while queue:
            node, path, edges, citations = queue.popleft()
            if len(edges) >= hops: continue
            for target, edge, source in sorted(arcs.get(node, []), key=lambda x: (x[0], x[1]['relation'], x[1]['anchor'] or '')):
                if target in seen: continue
                seen.add(target)
                newpath, newedges = path + [target], edges + [edge]
                newcitations = citations + [dict(note_id=source['note_id'], title=source['title'], content_hash=source['content_hash'], section_anchor=edge['anchor'], classification=edge['classification'])]
                result.append(NeighbourHit(target, node, edge['relation'], len(newedges), newpath, newedges, newcitations))
                queue.append((target, newpath, newedges, newcitations))
        return result

    def rebuild_from_vault(self, vault_path):
        root = Path(vault_path).resolve()
        if not root.is_dir(): raise ValueError('Vault root must be an existing directory')
        notes = [load_note(path, root) for path in vault_paths(root)]
        self._run('MATCH (n) WHERE n:Note OR n:Section DETACH DELETE n')
        for note in notes: self.index_note(note)
        return len(notes)

    def health(self):
        rows = self._run('''CALL { MATCH (n:Note) WHERE n.indexed = true RETURN count(n) AS note_count }
CALL { MATCH (s:Section) RETURN count(s) AS section_count, count(s.embedding) AS vector_count }
CALL { MATCH (:Note)-[e:LINKS_TO]->(:Note) RETURN count(e) AS edge_count }
RETURN note_count, section_count, edge_count, vector_count''')
        return dict(backend='neo4j', status='ok', **rows[0])

    def close(self):
        if self._owned: self.driver.close()
