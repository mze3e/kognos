"""PostgreSQL catalog and Apache AGE graph index."""
from __future__ import annotations

import json
import math
import re
from collections import deque
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from ..models import CatalogFilter, NeighbourHit, SearchHit, classification_at_most
from ..vault import _instant, extract_links, load_note, vault_paths


class PostgresAgeIndexBackend:
    def __init__(self, dsn: str | None = None, connection: Any | None = None,
                 graph_name: str = "kognos_graph", embedder: Any | None = None):
        if not isinstance(graph_name, str) or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", graph_name):
            raise ValueError("Invalid graph name")
        self._owned = connection is None
        if connection is None:
            try:
                import psycopg
            except ImportError as exc:
                raise ImportError("PostgreSQL adapter requires optional dependencies. Install with: pip install 'kognos[postgres]'") from exc
            connection = psycopg.connect(dsn)
        self.conn = connection
        self.graph_name = graph_name
        self.embedding_provider = embedder
        self.remote_max_classification = None

    def _execute(self, sql, params=()):
        return self.conn.execute(sql, params)

    def _commit(self):
        self.conn.commit()

    def _cypher(self, query, params=None):
        return self._execute("SELECT * FROM ag_catalog.cypher(%s, %s::cstring, %s::agtype) AS (result ag_catalog.agtype)",
                             (self.graph_name, query, json.dumps(params or {})))

    def ensure_schema(self):
        for sql in (
            "CREATE EXTENSION IF NOT EXISTS vector",
            "CREATE EXTENSION IF NOT EXISTS age",
            "CREATE TABLE IF NOT EXISTS kognos_notes (note_id text PRIMARY KEY, path text, title text, ontology_class text, collection text, classification text, zones text[], owner text, source_ref text, approval_status text, retention_date text, supersedes text, content_hash text, valid_from timestamptz, valid_to timestamptz, recorded_at timestamptz, recorded_until timestamptz, playbook_key text, version text, published_at text, body text, raw_text text)",
            "CREATE TABLE IF NOT EXISTS kognos_sections (note_id text, anchor text, heading text, level integer, classification text, body text, PRIMARY KEY(note_id, anchor))",
            "CREATE TABLE IF NOT EXISTS kognos_edges (source_id text, target_id text, relation text, classification text, anchor text, PRIMARY KEY(source_id, target_id, relation, anchor))",
            "CREATE TABLE IF NOT EXISTS kognos_vectors (note_id text, anchor text, embedding vector, dimensions integer, model_signature text, PRIMARY KEY(note_id, anchor))",
            "CREATE TABLE IF NOT EXISTS kognos_meta (key text PRIMARY KEY, value text)",
        ):
            self._execute(sql)
        self._execute("SELECT ag_catalog.create_graph(%s) WHERE NOT EXISTS (SELECT 1 FROM ag_catalog.ag_graph WHERE name = %s)", (self.graph_name, self.graph_name))
        self._commit()

    @staticmethod
    def _vector(vector, dimensions=None):
        try:
            result = [float(x) for x in vector]
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError("Invalid vector") from exc
        if not result or not all(math.isfinite(x) for x in result) or (dimensions is not None and len(result) != dimensions):
            raise ValueError("Invalid vector dimensions or non-finite values")
        return result

    def _signature(self):
        p = self.embedding_provider
        return json.dumps([p.model_name, p.dimensions]) if p else None

    def _stored_vector_info(self):
        return self._execute("SELECT dimensions, model_signature FROM kognos_vectors LIMIT 1").fetchone()

    def validate_embedding_provider(self):
        row = self._stored_vector_info()
        if row and (not self.embedding_provider or row[0] != self.embedding_provider.dimensions or row[1] != self._signature()):
            raise ValueError("Stored vectors require the matching embedding provider and dimensions")

    def index_note(self, note, vectors=None, *, embedding=None, model_signature=None):
        if embedding is not None:
            if vectors is not None: raise ValueError("Specify one vector input")
            vectors = embedding
        signature = model_signature if model_signature is not None else self._signature()
        if vectors is None and self.embedding_provider:
            p = self.embedding_provider
            allowed = [s for s in note.sections if (s.heading.strip() or s.body.strip()) and
                       (getattr(p, 'is_local', False) is True or (note.front_matter.approval_status == 'approved' and
                        self.remote_max_classification is not None and classification_at_most(s.classification, self.remote_max_classification)))]
            generated = p.embed_texts([(s.heading + '\n' + s.body).strip() for s in allowed]) if allowed else []
            if len(generated) != len(allowed): raise ValueError("Embedding provider returned invalid count")
            vectors = {s.anchor: v for s, v in zip(allowed, generated)}
        if vectors is None:
            prepared = {}
        elif isinstance(vectors, dict):
            prepared = {anchor: self._vector(v) for anchor, v in vectors.items()}
        else:
            v = self._vector(vectors)
            prepared = {s.anchor: v for s in note.sections}
        if set(prepared) - {s.anchor for s in note.sections}: raise ValueError("Unknown section anchor")
        info = self._stored_vector_info()
        for v in prepared.values():
            if self.embedding_provider and len(v) != self.embedding_provider.dimensions: raise ValueError("Vector dimension mismatch")
            if info and (len(v) != info[0] or signature != info[1]): raise ValueError("Vector model signature or dimension mismatch")
            if len(v) != len(next(iter(prepared.values()))): raise ValueError("Vector dimension mismatch")
        f = note.front_matter
        values = (note.note_id, str(note.path), f.title or note.note_id, f.ontology_class, f.collection, f.classification, f.zones, f.owner, f.source_ref, f.approval_status, f.retention_date, f.supersedes, note.content_hash, f.valid_from, f.valid_to, f.recorded_at, f.recorded_until, f.playbook_key, f.version, f.published_at, note.body, note.raw_text)
        columns = 'note_id,path,title,ontology_class,collection,classification,zones,owner,source_ref,approval_status,retention_date,supersedes,content_hash,valid_from,valid_to,recorded_at,recorded_until,playbook_key,version,published_at,body,raw_text'
        self._execute(f"INSERT INTO kognos_notes ({columns}) VALUES ({','.join(['%s'] * len(values))}) ON CONFLICT (note_id) DO UPDATE SET " + ','.join(f'{c}=EXCLUDED.{c}' for c in columns.split(',')[1:]), values)
        for table, key in [('kognos_sections','note_id'), ('kognos_edges','source_id'), ('kognos_vectors','note_id')]:
            self._execute(f"DELETE FROM {table} WHERE {key}=%s", (note.note_id,))
        self._cypher("MERGE (n:Note {note_id: $id}) RETURN n", {'id': note.note_id})
        self._cypher("MATCH (n:Note {note_id: $id})-[e:LINK]->() DELETE e RETURN count(n)", {'id': note.note_id})
        edges = []
        for s in note.sections:
            self._execute("INSERT INTO kognos_sections (note_id,anchor,heading,level,classification,body) VALUES (%s,%s,%s,%s,%s,%s) ON CONFLICT (note_id,anchor) DO UPDATE SET heading=EXCLUDED.heading,level=EXCLUDED.level,classification=EXCLUDED.classification,body=EXCLUDED.body", (note.note_id,s.anchor,s.heading,s.level,s.classification,s.body))
            edges.extend((l.source_id,l.target,l.relation,s.classification,s.anchor) for l in extract_links(s.body,note.note_id))
            if s.anchor in prepared:
                v = prepared[s.anchor]
                self._execute("INSERT INTO kognos_vectors (note_id,anchor,embedding,dimensions,model_signature) VALUES (%s,%s,%s::vector,%s,%s) ON CONFLICT (note_id,anchor) DO UPDATE SET embedding=EXCLUDED.embedding,dimensions=EXCLUDED.dimensions,model_signature=EXCLUDED.model_signature", (note.note_id,s.anchor,json.dumps(v),len(v),signature))
        if f.supersedes:
            edges.extend((l.source_id,l.target,l.relation,f.classification,'__preamble__') for l in extract_links('',note.note_id,f.supersedes))
        for source, target, relation, classification, anchor in set(edges):
            self._execute("INSERT INTO kognos_edges (source_id,target_id,relation,classification,anchor) VALUES (%s,%s,%s,%s,%s) ON CONFLICT (source_id,target_id,relation,anchor) DO UPDATE SET classification=EXCLUDED.classification", (source,target,relation,classification,anchor))
            self._cypher("MERGE (a:Note {note_id: $source}) MERGE (b:Note {note_id: $target}) MERGE (a)-[e:LINK {relation: $relation, anchor: $anchor}]->(b) SET e.classification = $classification RETURN e", dict(source=source,target=target,relation=relation,anchor=anchor,classification=classification))
        self._commit()

    def remove_note(self, note_id):
        for table, key in [('kognos_sections','note_id'), ('kognos_edges','source_id'), ('kognos_vectors','note_id')]:
            self._execute(f"DELETE FROM {table} WHERE {key}=%s", (note_id,))
        result = self._execute("DELETE FROM kognos_notes WHERE note_id=%s", (note_id,))
        self._cypher("MATCH (n:Note {note_id: $id}) DETACH DELETE n RETURN count(*)", {'id': note_id})
        self._commit()
        return result.rowcount > 0

    def filter_catalog(self, filters=None, *, limit=100):
        f = filters or CatalogFilter()
        if f.collections == [] or f.zones == [] or limit <= 0: return []
        columns = 'note_id,path,title,ontology_class,collection,classification,zones,owner,source_ref,approval_status,retention_date,supersedes,content_hash,valid_from,valid_to,recorded_at,recorded_until,playbook_key,version,published_at,body,raw_text'.split(',')
        rows = self._execute("SELECT " + ','.join(columns) + " FROM kognos_notes ORDER BY note_id").fetchall()
        now = datetime.now(timezone.utc)
        result = []
        for row in rows:
            d = dict(zip(columns, row))
            if f.collections is not None and d['collection'] not in f.collections: continue
            if f.zones is not None and not set(f.zones).intersection(d['zones'] or []): continue
            if not classification_at_most(d['classification'], f.max_classification): continue
            statuses = f.approval_statuses if f.approval_statuses is not None else (['approved','draft','in_review'] if f.allow_drafts else ['approved'])
            if d['approval_status'] not in statuses or (f.owner and d['owner'] != f.owner) or (f.ontology_class and d['ontology_class'] != f.ontology_class): continue
            if any((d[start] and _instant(d[start]) > point) or (d[end] and point >= _instant(d[end])) for start,end,point in [('valid_from','valid_to',_instant(f.as_of_valid) if f.as_of_valid else now),('recorded_at','recorded_until',_instant(f.as_of_recorded) if f.as_of_recorded else now)]): continue
            result.append(d)
            if len(result) >= limit: break
        return result

    def _hits(self, rows, filters, limit, min_score=0):
        f = filters or CatalogFilter()
        allowed = {n['note_id'] for n in self.filter_catalog(f, limit=2**31-1)}
        result = []
        for row in rows:
            hit = SearchHit(*row)
            if hit.note_id in allowed and classification_at_most(hit.classification, f.max_classification) and hit.score > min_score:
                result.append(hit)
                if len(result) >= limit: break
        return result

    def search_text(self, query, filters=None, limit=10):
        if not query.strip() or limit <= 0 or (filters and (filters.collections == [] or filters.zones == [])): return []
        rows = self._execute("SELECT n.note_id,n.path,s.anchor,n.title,s.classification,n.content_hash,s.body,ts_rank(to_tsvector('simple', coalesce(n.title,'') || ' ' || coalesce(s.heading,'') || ' ' || coalesce(s.body,'')), plainto_tsquery('simple', %s)) AS score FROM kognos_notes n JOIN kognos_sections s ON s.note_id=n.note_id WHERE to_tsvector('simple', coalesce(n.title,'') || ' ' || coalesce(s.heading,'') || ' ' || coalesce(s.body,'')) @@ plainto_tsquery('simple', %s) ORDER BY score DESC,n.note_id,s.anchor", (query,query)).fetchall()
        return self._hits(rows, filters, limit)

    def search_vector(self, vector, filters=None, limit=10, min_score=0.0, model_signature=None):
        if not math.isfinite(min_score): raise ValueError("Invalid minimum score")
        info = self._stored_vector_info()
        v = self._vector(vector, info[0] if info else (self.embedding_provider.dimensions if self.embedding_provider else None))
        signature = model_signature if model_signature is not None else self._signature()
        if info and signature != info[1]: raise ValueError("Vector model signature mismatch")
        if limit <= 0 or not any(v) or (filters and (filters.collections == [] or filters.zones == [])): return []
        rows = self._execute("SELECT n.note_id,n.path,s.anchor,n.title,s.classification,n.content_hash,s.body,1 - (v.embedding <=> %s::vector) AS score FROM kognos_vectors v JOIN kognos_sections s ON s.note_id=v.note_id AND s.anchor=v.anchor JOIN kognos_notes n ON n.note_id=s.note_id WHERE 1 - (v.embedding <=> %s::vector) > 0 AND 1 - (v.embedding <=> %s::vector) >= %s ORDER BY score DESC,n.note_id,s.anchor", (json.dumps(v),json.dumps(v),json.dumps(v),min_score)).fetchall()
        return self._hits((row for row in rows if row[-1] >= min_score), filters, limit)

    def neighbours(self, note_id, max_hops=1, depth=None, filters=None, direction='out', link_types=None):
        hops = max_hops if depth is None else depth
        if not isinstance(hops,int) or isinstance(hops,bool) or not 1 <= hops <= 5 or direction not in ('out','in','both'): raise ValueError('Invalid traversal parameters')
        f = filters or CatalogFilter()
        records = {n['note_id']: n for n in self.filter_catalog(f,limit=2**31-1)}
        if note_id not in records: return []
        self._cypher("MATCH (n:Note {note_id: $id}) RETURN n", {'id': note_id})
        rows = self._execute("SELECT source_id,target_id,relation,classification,anchor FROM kognos_edges ORDER BY source_id,target_id,relation,anchor").fetchall()
        arcs = {}
        for source,target,relation,classification,anchor in rows:
            if source not in records or target not in records or not classification or not classification_at_most(classification,f.max_classification) or (link_types is not None and relation not in link_types): continue
            e = dict(source_id=source,target_id=target,relation=relation,classification=classification,anchor=anchor)
            if direction in ('out','both'): arcs.setdefault(source,[]).append((target,e))
            if direction in ('in','both'): arcs.setdefault(target,[]).append((source,e))
        queue = deque([(note_id,[note_id],[])])
        seen = {note_id}
        result = []
        while queue:
            node,path,edges = queue.popleft()
            if len(edges) >= hops: continue
            for target,edge in sorted(arcs.get(node,[]), key=lambda x:(x[0],x[1]['relation'],x[1]['anchor'] or '')):
                if target in seen: continue
                seen.add(target)
                newpath, newedges = path+[target], edges+[edge]
                citations = [dict(note_id=records[e['source_id']]['note_id'],title=records[e['source_id']]['title'],content_hash=records[e['source_id']]['content_hash'],section_anchor=e['anchor'],classification=e['classification']) for e in newedges]
                result.append(NeighbourHit(target,node,edge['relation'],len(newedges),newpath,newedges,citations))
                queue.append((target,newpath,newedges))
        return result

    def rebuild_from_vault(self, vault_path):
        root = Path(vault_path).resolve()
        if not root.is_dir(): raise ValueError('Vault root must be an existing directory')
        notes = [load_note(path,root) for path in vault_paths(root)]
        for table in ('kognos_vectors','kognos_edges','kognos_sections','kognos_notes','kognos_meta'):
            self._execute(f'DELETE FROM {table}')
        self._cypher('MATCH (n:Note) DETACH DELETE n RETURN count(*)')
        self._commit()
        for note in notes: self.index_note(note)
        return len(notes)

    def health(self):
        counts = [self._execute(f'SELECT count(*) FROM {table}').fetchone()[0] for table in ('kognos_notes','kognos_sections','kognos_edges','kognos_vectors')]
        return dict(backend='postgres',status='ok',note_count=counts[0],section_count=counts[1],edge_count=counts[2],vector_count=counts[3],age_graph=self.graph_name)

    def close(self):
        if self._owned: self.conn.close()
