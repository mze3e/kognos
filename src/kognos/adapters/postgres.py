"""PostgreSQL catalog and Apache AGE graph index."""
from __future__ import annotations

import json
import time
import math
import re
from collections import deque
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any

from ..index import PARSER_VERSION, search_terms
from ..models import CatalogFilter, NeighbourHit, SearchHit, classification_at_most
from ..vault import _instant, extract_links, load_note, vault_paths, read_end_records, read_unconflicted_end_records, read_replaced_closures


def _iso_out(val):
    if isinstance(val, datetime):
        return _instant(val).isoformat()
    return val.isoformat() if isinstance(val, date) else val


class PostgresAgeIndexBackend:
    def __init__(self, dsn: str | None = None, connection: Any | None = None,
                 graph_name: str = "kognos_graph", embedder: Any | None = None):
        if not isinstance(graph_name, str) or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]{0,62}", graph_name):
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
        self._ledger_error = None
        if hasattr(self.conn, "execute"):
            self._prepare_session()

    def _prepare_session(self):
        autocommit = bool(getattr(self.conn, "autocommit", False))
        if autocommit:
            try:
                self._execute("LOAD 'age'")
            except Exception:
                pass
        else:
            try:
                self._execute("SAVEPOINT kognos_session")
                self._execute("LOAD 'age'")
                self._execute("RELEASE SAVEPOINT kognos_session")
            except Exception:
                try:
                    self._execute("ROLLBACK TO SAVEPOINT kognos_session")
                except Exception:
                    if self._owned:
                        try:
                            self.conn.rollback()
                        except Exception:
                            pass
        self._execute('SET search_path = public, ag_catalog')
        if self._owned:
            try:
                self.conn.commit()
            except Exception:
                pass

    def _execute(self, sql, params=()):
        if not self._owned and not str(sql).startswith(("SET search_path", "LOAD ", "SAVEPOINT", "RELEASE ", "ROLLBACK ")):
            self.conn.execute('SET search_path = public, ag_catalog')
        return self.conn.execute(sql, params)

    def _begin(self):
        # On autocommit, open the transaction that the caller's _commit() or rollback() closes.
        if getattr(self.conn, "autocommit", False) and self.conn.info.transaction_status == 0:
            self._execute("BEGIN")

    def _commit(self):
        self.conn.commit()

    def _cypher(self, query, params=None):
        if "$$" in query:
            raise ValueError("Invalid static Cypher query")
        return self._execute(
            f"SELECT * FROM ag_catalog.cypher('{self.graph_name}', $${query}$$, %s::agtype) AS (result ag_catalog.agtype)",
            (json.dumps(params or {}),))

    def ensure_schema(self):
        self._prepare_session()
        self._adopt_step4_tables()
        for sql in (
            "CREATE EXTENSION IF NOT EXISTS vector",
            "CREATE EXTENSION IF NOT EXISTS age",
            "CREATE TABLE IF NOT EXISTS kognos_notes (graph_name text NOT NULL, note_id text, path text, title text, ontology_class text, collection text, classification text, zones text[], owner text, source_ref text, approval_status text, retention_date text, supersedes text, content_hash text, valid_from timestamptz, valid_to timestamptz, recorded_at timestamptz, recorded_until timestamptz, playbook_key text, version text, published_at text, body text, raw_text text, indexed_at text, PRIMARY KEY(graph_name, note_id))",
            "CREATE TABLE IF NOT EXISTS kognos_sections (graph_name text NOT NULL, note_id text, anchor text, heading text, level integer, classification text, body text, position integer, PRIMARY KEY(graph_name, note_id, anchor))",
            "CREATE TABLE IF NOT EXISTS kognos_edges (graph_name text NOT NULL, source_id text, target_id text, relation text, classification text, anchor text, PRIMARY KEY(graph_name, source_id, target_id, relation, anchor))",
            "CREATE TABLE IF NOT EXISTS kognos_vectors (graph_name text NOT NULL, note_id text, anchor text, embedding vector, dimensions integer, model_signature text, PRIMARY KEY(graph_name, note_id, anchor))",
            "CREATE TABLE IF NOT EXISTS kognos_signals (id bigint GENERATED BY DEFAULT AS IDENTITY, graph_name text NOT NULL, event_type text, payload text, created_at text, PRIMARY KEY(graph_name, id))",
            "CREATE TABLE IF NOT EXISTS kognos_proposals (proposal_id text, graph_name text NOT NULL, kind text, payload text, submitted_by text, status text, created_at text, PRIMARY KEY(graph_name, proposal_id))",
            "CREATE TABLE IF NOT EXISTS kognos_end_records (graph_name text NOT NULL, note_id text NOT NULL, event_json text NOT NULL, PRIMARY KEY(graph_name, note_id))",
            "CREATE TABLE IF NOT EXISTS kognos_meta (graph_name text NOT NULL, key text, value text, PRIMARY KEY(graph_name, key))",
            "CREATE TABLE IF NOT EXISTS kognos_note_events (graph_name text NOT NULL, seq bigint GENERATED BY DEFAULT AS IDENTITY, note_id text NOT NULL, field text NOT NULL, timestamp text NOT NULL, PRIMARY KEY(graph_name, note_id, field, timestamp))",
        ):
            self._execute(sql)
        # ALTER TABLE and CREATE INDEX lock out readers, so issue them only when needed.
        columns = {r[0] for r in self._execute("SELECT attname FROM pg_attribute WHERE attrelid = to_regclass('public.kognos_note_events') AND attnum > 0 AND NOT attisdropped").fetchall()}
        if "scope" not in columns:
            self._execute("ALTER TABLE kognos_note_events ADD COLUMN IF NOT EXISTS scope text")
        indexes = {r[0] for r in self._execute("SELECT indexname FROM pg_indexes WHERE schemaname = 'public' AND tablename = 'kognos_note_events'").fetchall()}
        if "kognos_note_events_pkey" in indexes:  # Separate check: an earlier upgrade may have stopped half way.
            self._execute("ALTER TABLE kognos_note_events DROP CONSTRAINT IF EXISTS kognos_note_events_pkey")
        for name, cols, kind in (("kognos_note_events_sequence", "graph_name, seq", "UNIQUE "), ("kognos_note_events_key", "graph_name, note_id, field", "")):
            if name not in indexes:
                self._execute(f"CREATE {kind}INDEX IF NOT EXISTS {name} ON kognos_note_events ({cols})")
        self._execute("SELECT ag_catalog.create_graph(%s) WHERE NOT EXISTS (SELECT 1 FROM ag_catalog.ag_graph WHERE name = %s)", (self.graph_name, self.graph_name))
        self._commit()

    def _adopt_step4_tables(self):
        tables = ("kognos_notes", "kognos_sections", "kognos_edges", "kognos_vectors", "kognos_signals", "kognos_proposals", "kognos_end_records", "kognos_meta")
        try:
            self._execute("SELECT to_regclass(%s)", ("public.kognos_notes",)).fetchone()
        except Exception:
            try:
                self.conn.rollback()
            except Exception:
                pass
            self._prepare_session()
            return
        for table in tables:
            public = self._execute("SELECT to_regclass(%s)", (f"public.{table}",)).fetchone()[0]
            legacy = self._execute("SELECT to_regclass(%s)", (f"ag_catalog.{table}",)).fetchone()[0]
            if legacy and not public:
                self._execute(f"ALTER TABLE ag_catalog.{table} SET SCHEMA public")
            elif legacy and public:
                public_count = self._execute(f"SELECT count(*) FROM public.{table}").fetchone()[0]
                legacy_count = self._execute(f"SELECT count(*) FROM ag_catalog.{table}").fetchone()[0]
                if public_count == 0 and legacy_count:
                    self._execute(f"DROP TABLE public.{table}")
                    self._execute(f"ALTER TABLE ag_catalog.{table} SET SCHEMA public")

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
        return self._execute("SELECT dimensions, model_signature FROM kognos_vectors WHERE graph_name = %s LIMIT 1", (self.graph_name,)).fetchone()

    def validate_embedding_provider(self):
        row = self._stored_vector_info()
        if row and (not self.embedding_provider or row[0] != self.embedding_provider.dimensions or row[1] != self._signature()):
            raise ValueError("Stored vectors require the matching embedding provider and dimensions")

    def index_note(self, note, vectors=None, *, embedding=None, model_signature=None):
        try:
            self._begin()
            self._index_note(note, vectors, embedding=embedding, model_signature=model_signature)
            self._commit()
        except Exception:
            self.conn.rollback()
            self._prepare_session()
            raise

    def _index_note(self, note, vectors=None, *, embedding=None, model_signature=None):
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
        # Before any row write, so this cannot deadlock against a sync or rebuild. Embedding stays outside it.
        self._lock_closures()
        f = note.front_matter
        values = (self.graph_name, note.note_id, str(note.path), f.title or note.note_id, f.ontology_class, f.collection, f.classification, f.zones, f.owner, f.source_ref, f.approval_status, f.retention_date, f.supersedes, note.content_hash, *(_instant(v).isoformat() if v else None for v in (f.valid_from, f.valid_to, f.recorded_at, f.recorded_until)), f.playbook_key, f.version, f.published_at, note.body, note.raw_text, datetime.now(timezone.utc).isoformat())
        columns = 'graph_name,note_id,path,title,ontology_class,collection,classification,zones,owner,source_ref,approval_status,retention_date,supersedes,content_hash,valid_from,valid_to,recorded_at,recorded_until,playbook_key,version,published_at,body,raw_text,indexed_at'
        self._execute(f"INSERT INTO kognos_notes ({columns}) VALUES ({','.join(['%s'] * len(values))}) ON CONFLICT (graph_name,note_id) DO UPDATE SET " + ','.join(f'{c}=EXCLUDED.{c}' for c in columns.split(',')[2:]), values)
        for table, key in [('kognos_sections','note_id'), ('kognos_edges','source_id'), ('kognos_vectors','note_id')]:
            self._execute(f"DELETE FROM {table} WHERE graph_name = %s AND {key}=%s", (self.graph_name, note.note_id,))
        self._execute("INSERT INTO kognos_meta (graph_name,key,value) VALUES (%s,%s,%s) ON CONFLICT (graph_name,key) DO UPDATE SET value=EXCLUDED.value", (self.graph_name,'last_indexed_at',datetime.now(timezone.utc).isoformat()))
        self._cypher("MERGE (n:Note {note_id: $id}) SET n.indexed = true RETURN n", {'id': note.note_id})
        self._cypher("MATCH (n:Note {note_id: $id})-[e:LINK]->() DELETE e RETURN count(n)", {'id': note.note_id})
        edges = []
        for position, s in enumerate(note.sections):
            self._execute("INSERT INTO kognos_sections (graph_name,note_id,anchor,heading,level,classification,body,position) VALUES (%s,%s,%s,%s,%s,%s,%s,%s) ON CONFLICT (graph_name,note_id,anchor) DO UPDATE SET heading=EXCLUDED.heading,level=EXCLUDED.level,classification=EXCLUDED.classification,body=EXCLUDED.body,position=EXCLUDED.position", (self.graph_name,note.note_id,s.anchor,s.heading,s.level,s.classification,s.body,position))
            edges.extend((l.source_id,l.target,l.relation,s.classification,s.anchor) for l in extract_links(s.body,note.note_id))
            if s.anchor in prepared:
                v = prepared[s.anchor]
                self._execute("INSERT INTO kognos_vectors (graph_name,note_id,anchor,embedding,dimensions,model_signature) VALUES (%s,%s,%s,%s::vector,%s,%s) ON CONFLICT (graph_name,note_id,anchor) DO UPDATE SET embedding=EXCLUDED.embedding,dimensions=EXCLUDED.dimensions,model_signature=EXCLUDED.model_signature", (self.graph_name,note.note_id,s.anchor,json.dumps(v),len(v),signature))
        if f.supersedes:
            edges.extend((l.source_id,l.target,l.relation,f.classification,'__preamble__') for l in extract_links('',note.note_id,f.supersedes))
        for source, target, relation, classification, anchor in set(edges):
            self._execute("INSERT INTO kognos_edges (graph_name,source_id,target_id,relation,classification,anchor) VALUES (%s,%s,%s,%s,%s,%s) ON CONFLICT (graph_name,source_id,target_id,relation,anchor) DO UPDATE SET classification=EXCLUDED.classification", (self.graph_name,source,target,relation,classification,anchor))
            self._cypher("MERGE (a:Note {note_id: $source}) MERGE (b:Note {note_id: $target}) MERGE (a)-[e:LINK {relation: $relation, anchor: $anchor}]->(b) SET e.classification = $classification RETURN e", dict(source=source,target=target,relation=relation,anchor=anchor,classification=classification))
        if note.front_matter.ontology_class == 'Signal':
            self._record_note_events(self.get_note(note.note_id))

    def remove_note(self, note_id):
        try:
            self._begin()
            result = self._remove_note(note_id)
            self._commit()
            return result
        except Exception:
            self.conn.rollback()
            raise

    def _remove_note(self, note_id):
        self._lock_closures()
        for table, key in [('kognos_sections','note_id'), ('kognos_edges','source_id'), ('kognos_vectors','note_id')]:
            self._execute(f"DELETE FROM {table} WHERE graph_name = %s AND {key}=%s", (self.graph_name, note_id,))
        result = self._execute("DELETE FROM kognos_notes WHERE graph_name = %s AND note_id=%s", (self.graph_name, note_id,))
        self._cypher("MATCH (n:Note {note_id: $id}) SET n.indexed = false, n.title = null, n.classification = null WITH n OPTIONAL MATCH (n)-[e:LINK]->() DELETE e RETURN count(n)", {'id': note_id})
        return result.rowcount > 0

    def filter_catalog(self, filters=None, *, limit=100):
        f = filters or CatalogFilter()
        if f.collections == [] or f.zones == [] or limit <= 0: return []
        columns = self._note_columns
        rows = self._execute("SELECT " + ','.join(columns) + " FROM kognos_notes WHERE graph_name = %s ORDER BY note_id", (self.graph_name,)).fetchall()
        now = datetime.now(timezone.utc)
        # One statement, so a replacement cannot commit between reading a closure and the history that keeps it.
        closures = {}
        for key, value in self._execute("SELECT note_id, event_json FROM kognos_end_records WHERE graph_name=%s UNION ALL SELECT key, value FROM kognos_meta WHERE graph_name=%s AND key LIKE %s", (self.graph_name, self.graph_name, 'closures:%')).fetchall():
            value = json.loads(value)
            if isinstance(value, list):  # A history row, keyed 'closures:<note_id>'.
                closures.setdefault(key[len('closures:'):], []).extend(value)
            else:
                closures.setdefault(key, []).append(value)
        result = []
        for row in rows:
            d = {k: _iso_out(v) for k, v in zip(columns, row)}
            d['zones'] = list(d['zones'] or [])
            if f.collections is not None and d['collection'] not in f.collections: continue
            if f.zones is not None and not set(f.zones).intersection(d['zones'] or []): continue
            if not classification_at_most(d['classification'], f.max_classification): continue
            statuses = f.approval_statuses if f.approval_statuses is not None else (['approved','draft','in_review'] if f.allow_drafts else ['approved'])
            if d['approval_status'] not in statuses or (f.owner and d['owner'] != f.owner) or (f.ontology_class and d['ontology_class'] != f.ontology_class): continue
            for closure in closures.get(d['note_id'], []):
                if (_instant(f.as_of_recorded) if f.as_of_recorded else now) < _instant(closure['recorded_until']):
                    continue
                if not d['valid_to'] or _instant(closure['valid_to']) < _instant(d['valid_to']): d['valid_to'] = closure['valid_to']
            from ..vault import parse_front_matter
            try:
                extra = parse_front_matter(d['raw_text'])[0]
            except ValueError:
                continue  # Hide a note that no longer parses; do not fail the whole read.
            expiry = extra.get('expires_at')
            try:
                if extra.get('run_id') and not expiry and not extra.get('source_ref') and not extra.get('verifier') and not extra.get('knowledge_lead_approval'): continue
                if expiry and _instant(expiry) <= now: continue
            except (ValueError, TypeError):
                continue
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
        if not re.findall(r'\w+', query) or limit <= 0 or (filters and (filters.collections == [] or filters.zones == [])): return []
        expression = ' | '.join(search_terms(query.lower()))
        rows = self._execute("SELECT n.note_id,n.path,s.anchor,n.title,s.classification,n.content_hash,s.body,ts_rank(to_tsvector('simple', coalesce(n.title,'') || ' ' || coalesce(s.heading,'') || ' ' || coalesce(s.body,'')), to_tsquery('simple', %s)) AS score FROM kognos_notes n JOIN kognos_sections s ON s.graph_name=n.graph_name AND s.note_id=n.note_id WHERE n.graph_name = %s AND to_tsvector('simple', coalesce(n.title,'') || ' ' || coalesce(s.heading,'') || ' ' || coalesce(s.body,'')) @@ to_tsquery('simple', %s) ORDER BY score DESC,n.note_id,s.anchor", (expression, self.graph_name, expression)).fetchall()
        return self._hits(rows, filters, limit)

    def search_vector(self, vector, filters=None, limit=10, min_score=0.0, model_signature=None):
        if not math.isfinite(min_score): raise ValueError("Invalid minimum score")
        info = self._stored_vector_info()
        v = self._vector(vector, info[0] if info else (self.embedding_provider.dimensions if self.embedding_provider else None))
        signature = model_signature if model_signature is not None else self._signature()
        if info and signature != info[1]: raise ValueError("Vector model signature mismatch")
        if limit <= 0 or not any(v) or (filters and (filters.collections == [] or filters.zones == [])): return []
        rows = self._execute("SELECT n.note_id,n.path,s.anchor,n.title,s.classification,n.content_hash,s.body,1 - (v.embedding <=> %s::vector) AS score FROM kognos_vectors v JOIN kognos_sections s ON s.graph_name=v.graph_name AND s.note_id=v.note_id AND s.anchor=v.anchor JOIN kognos_notes n ON n.graph_name=s.graph_name AND n.note_id=s.note_id WHERE v.graph_name = %s AND 1 - (v.embedding <=> %s::vector) > 0 AND 1 - (v.embedding <=> %s::vector) >= %s ORDER BY score DESC,n.note_id,s.anchor", (json.dumps(v),self.graph_name,json.dumps(v),json.dumps(v),min_score)).fetchall()
        return self._hits((row for row in rows if row[-1] >= min_score), filters, limit)

    def neighbours(self, note_id, max_hops=1, depth=None, filters=None, direction='out', link_types=None, relation=None):
        if relation is not None:
            selected = {link_types} if isinstance(link_types, str) else set(link_types) if link_types is not None else None
            link_types = [relation] if selected is None or relation in selected else []
        hops = max_hops if depth is None else depth
        if not isinstance(hops,int) or isinstance(hops,bool) or not 1 <= hops <= 5 or direction not in ('out','in','both'): raise ValueError('Invalid traversal parameters')
        if isinstance(link_types, str): link_types = [link_types]
        f = filters or CatalogFilter(max_classification="public")
        records = {n['note_id']: n for n in self.filter_catalog(f,limit=2**31-1)}
        if note_id not in records: return []
        self._cypher("MATCH (n:Note {note_id: $id}) RETURN n", {'id': note_id})
        rows = self._execute("SELECT source_id,target_id,relation,classification,anchor FROM kognos_edges WHERE graph_name = %s ORDER BY source_id,target_id,relation,anchor", (self.graph_name,)).fetchall()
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
                if target in path: continue
                first_visit = target not in seen
                seen.add(target)
                newpath, newedges = path+[target], edges+[edge]
                citations = []
                for e in newedges:
                    source = records[e['source_id']]
                    front = e['relation'] == 'supersedes' and e['anchor'] == '__preamble__'
                    citation = {k: source.get(k) for k in ('note_id', 'path', 'title', 'content_hash', 'source_ref', 'approval_status', 'valid_from', 'valid_to', 'recorded_at', 'recorded_until')}
                    citation.update(section_anchor=None if front else e['anchor'], source_kind='front_matter' if front else 'section', classification=e['classification'])
                    citations.append(citation)
                result.append(NeighbourHit(target,node,edge['relation'],len(newedges),newpath,newedges,citations))
                if first_visit: queue.append((target,newpath,newedges))
        return result

    def rebuild_from_vault(self, vault_path):
        try:
            count = self._rebuild_from_vault(vault_path)
            self._commit()
            return count
        except Exception as exc:
            self.conn.rollback()
            self._ledger_error = str(exc)
            try:
                self._execute("INSERT INTO kognos_meta (graph_name,key,value) VALUES (%s,%s,%s) ON CONFLICT (graph_name,key) DO UPDATE SET value=EXCLUDED.value", (self.graph_name, 'ledger_error', str(exc)))
                self._commit()
            except Exception:
                pass
            raise

    def _rebuild_from_vault(self, vault_path):
        root = Path(vault_path).resolve()
        if not root.is_dir(): raise ValueError('Vault root must be an existing directory')
        records = self._validated_ledger(root, accept_vault=True)
        self._lock_closures()
        notes = [load_note(path, root) for path in vault_paths(root)]
        records = read_end_records(root)  # Under the lock, so none recorded meanwhile is dropped.
        for table in ('kognos_vectors','kognos_edges','kognos_sections','kognos_notes','kognos_meta','kognos_end_records'):
            self._execute(f'DELETE FROM {table} WHERE graph_name = %s', (self.graph_name,))
        self._cypher('MATCH (n:Note) DETACH DELETE n RETURN count(*)')
        self.sync_end_records(records)
        self.sync_closure_history(read_replaced_closures(root))
        self._execute("INSERT INTO kognos_meta (graph_name,key,value) VALUES (%s,%s,%s)", (self.graph_name, 'vault_root', str(root)))
        # Finish the other row writes before the feed lock, in the same order as sync_vault,
        # so a closing note on another connection cannot deadlock against this rebuild.
        for note in notes: self._index_note(note)
        for event in records:
            self._emit_closure_signal(event)
        return len(notes)

    def health(self):
        counts = [self._execute(f'SELECT count(*) FROM {table} WHERE graph_name = %s', (self.graph_name,)).fetchone()[0] for table in ('kognos_notes','kognos_sections','kognos_edges','kognos_vectors')]
        return dict(backend='postgres',status='ok',note_count=counts[0],section_count=counts[1],edge_count=counts[2],vector_count=counts[3],age_graph=self.graph_name)

    _note_columns = 'note_id,path,title,ontology_class,collection,classification,zones,owner,source_ref,approval_status,retention_date,supersedes,content_hash,valid_from,valid_to,recorded_at,recorded_until,playbook_key,version,published_at,body,raw_text,indexed_at'.split(',')

    def get_note(self, note_id):
        row = self._execute("SELECT " + ','.join(self._note_columns) + " FROM kognos_notes WHERE graph_name = %s AND note_id = %s", (self.graph_name, note_id)).fetchone()
        if row is None: return None
        result = {k: _iso_out(v) for k, v in zip(self._note_columns, row)}
        result['zones'] = list(result['zones'] or [])
        return result

    def get_sections(self, note_id, anchor=None):
        columns = ('note_id', 'anchor', 'heading', 'level', 'classification', 'body')
        rows = self._execute("SELECT note_id,anchor,heading,level,classification,body FROM kognos_sections WHERE graph_name = %s AND note_id = %s AND (%s::text IS NULL OR anchor = %s) ORDER BY position", (self.graph_name, note_id, anchor, anchor)).fetchall()
        return [dict(zip(columns, row)) for row in rows]

    def sync_note_events(self):
        for note in self.list_signal_notes():
            self._record_note_events(note)

    def _lock_feed(self):
        # Serialize id assignment and commit order, so a cursor never passes an uncommitted id.
        self._begin()  # Otherwise, on autocommit, the lock ends with its own statement.
        self._execute("SELECT pg_advisory_xact_lock(hashtextextended(%s, 0))", (self.graph_name + ':note_events',))

    def _lock_closures(self):
        # Held to commit. Taken before any row write, so a sync and a closure take turns.
        self._begin()
        self._execute("SELECT pg_advisory_xact_lock(hashtextextended(%s, 0))", (self.graph_name + ':closures',))

    def _record_note_events(self, note):
        from kognos.vault import current_note_events
        self._lock_feed()
        scope = json.dumps([note.get('collection'), sorted(note.get('zones') or []), note.get('classification'), note.get('approval_status')], separators=(',', ':'))
        for event in current_note_events([note], include_future=True):
            stamp = _instant(event['timestamp']).isoformat()
            rows = self._execute("SELECT seq,timestamp,scope FROM kognos_note_events WHERE graph_name=%s AND note_id=%s AND field=%s ORDER BY seq DESC", (self.graph_name, event['note_id'], event['field'])).fetchall()
            prior = next((row for row in rows if _instant(row[1]).isoformat() == stamp), None)
            if prior and prior[2] is None:
                self._execute("UPDATE kognos_note_events SET scope=%s WHERE graph_name=%s AND seq=%s", (scope, self.graph_name, prior[0]))
            elif not prior or prior[2] != scope:
                self._execute("INSERT INTO kognos_note_events (graph_name,note_id,field,timestamp,scope) VALUES (%s,%s,%s,%s,%s)", (self.graph_name, event['note_id'], event['field'], stamp, scope))

    def list_note_events(self, after=0):
        rows = self._execute("SELECT seq,note_id,field,timestamp,scope FROM kognos_note_events WHERE graph_name=%s AND seq>%s ORDER BY seq", (self.graph_name, after)).fetchall()
        return [dict(seq=row[0], note_id=row[1], field=row[2], timestamp=_instant(row[3]).isoformat(), scope=row[4]) for row in rows]

    def list_signal_notes(self):
        rows = self._execute("SELECT note_id FROM kognos_notes WHERE graph_name = %s AND ontology_class = %s ORDER BY note_id", (self.graph_name, 'Signal')).fetchall()
        return [note for row in rows if (note := self.get_note(row[0]))]  # One may be removed between the reads.

    def list_signals(self, after_id=0, limit=50):
        rows = self._execute("SELECT id,event_type,payload,created_at FROM kognos_signals WHERE graph_name = %s AND id > %s ORDER BY id LIMIT %s", (self.graph_name, after_id, limit)).fetchall()
        from kognos.signals import unpack_signal
        return [unpack_signal(dict(id=row[0], event_type=row[1], payload=json.loads(row[2]) if isinstance(row[2], str) else row[2], created_at=_iso_out(row[3]))) for row in rows]

    def emit_signal(self, caller, event_type, payload, collection, zones, classification="internal", approval_status="approved", occurred_at=None):
        from kognos.signals import emit_signal
        return emit_signal(self, caller, event_type, payload, collection, zones, classification, approval_status, occurred_at)

    def record_signal(self, event_type, payload):
        from kognos.signals import assert_recordable_signal
        assert_recordable_signal(event_type, payload)
        try:
            self._lock_feed()
            row = self._execute("INSERT INTO kognos_signals (graph_name,event_type,payload,created_at) VALUES (%s,%s,%s,%s) RETURNING id", (self.graph_name,event_type,json.dumps(payload),datetime.now(timezone.utc).isoformat())).fetchone()
            self._commit()
            return row[0]
        except Exception:
            self.conn.rollback()
            raise

    def record_proposal(self, proposal_id, kind, payload, submitted_by, status="pending"):
        if status != 'pending': raise ValueError("The proposals table only supports pending proposals")
        created_at = datetime.now(timezone.utc).isoformat()
        try:
            self._execute("INSERT INTO kognos_proposals (proposal_id,graph_name,kind,payload,submitted_by,status,created_at) VALUES (%s,%s,%s,%s,%s,%s,%s)", (proposal_id,self.graph_name,kind,json.dumps(payload),submitted_by,status,created_at))
            self._commit()
        except Exception:
            self.conn.rollback()
            raise
        return dict(proposal_id=proposal_id, kind=kind, payload=payload, submitted_by=submitted_by, status=status, created_at=created_at)

    def _validated_ledger(self, root, *, accept_vault=False):
        try:
            records = read_end_records(root) if accept_vault else read_unconflicted_end_records(root, self.get_end_record)
        except Exception as exc:
            self._ledger_error = str(exc)
            try:
                self._execute("INSERT INTO kognos_meta (graph_name,key,value) VALUES (%s,%s,%s) ON CONFLICT (graph_name,key) DO UPDATE SET value=EXCLUDED.value", (self.graph_name, 'ledger_error', str(exc)))
                self._commit()
            except Exception:
                self.conn.rollback()
                self._prepare_session()
            raise ValueError('Invalid closure ledger') from exc
        self._ledger_error = None
        try:
            self._execute("DELETE FROM kognos_meta WHERE graph_name=%s AND key=%s", (self.graph_name, 'ledger_error'))
            self._commit()
        except Exception:
            self.conn.rollback()
            self._prepare_session()
        return records

    def get_vault_root(self):
        row = self._execute("SELECT value FROM kognos_meta WHERE graph_name=%s AND key=%s", (self.graph_name, 'vault_root')).fetchone()
        return row[0] if row else None

    def mark_proposal_applied(self, proposal_id):
        row = self.get_proposal(proposal_id)
        if not row:
            raise ValueError('Proposal unavailable')
        payload = {**row['payload'], '_applied': True}
        self._execute("UPDATE kognos_proposals SET payload=%s WHERE graph_name=%s AND proposal_id=%s", (json.dumps(payload), self.graph_name, proposal_id))
        self._commit()

    def get_proposal(self, proposal_id):
        row = self._execute("SELECT kind,payload,submitted_by FROM kognos_proposals WHERE graph_name=%s AND proposal_id=%s", (self.graph_name, proposal_id)).fetchone()
        return dict(kind=row[0], payload=json.loads(row[1]) if isinstance(row[1], str) else row[1], submitted_by=row[2]) if row else None

    def replace_end_record(self, event):
        try:
            self._lock_closures()
            replaced = self.get_closures(event['note_id'])
            if replaced:
                self._put_closures(event['note_id'], [c for i, c in enumerate(replaced) if c not in replaced[:i]])
            self._execute("UPDATE kognos_end_records SET event_json=%s WHERE graph_name=%s AND note_id=%s", (json.dumps(event), self.graph_name, event['note_id']))
            self._emit_closure_signal(event)
            self._commit()
        except Exception:
            self.conn.rollback()
            raise

    def get_end_record(self, note_id):
        row = self._execute("SELECT event_json FROM kognos_end_records WHERE graph_name=%s AND note_id=%s", (self.graph_name, note_id)).fetchone()
        return json.loads(row[0]) if row else None

    def get_closures(self, note_id):
        current = self.get_end_record(note_id)
        row = self._execute("SELECT value FROM kognos_meta WHERE graph_name=%s AND key=%s", (self.graph_name, 'closures:' + note_id)).fetchone()
        return ([current] if current else []) + (json.loads(row[0]) if row else [])

    def _put_closures(self, note_id, events):
        self._execute("INSERT INTO kognos_meta (graph_name,key,value) VALUES (%s,%s,%s) ON CONFLICT (graph_name,key) DO UPDATE SET value=EXCLUDED.value", (self.graph_name, 'closures:' + note_id, json.dumps(events)))

    def sync_closure_history(self, history):
        self._execute("DELETE FROM kognos_meta WHERE graph_name=%s AND key LIKE %s", (self.graph_name, 'closures:%'))
        for note_id, events in history.items():
            self._put_closures(note_id, events)

    def sync_end_records(self, records):
        self._execute("DELETE FROM kognos_end_records WHERE graph_name=%s", (self.graph_name,))
        for event in records:
            self._execute("INSERT INTO kognos_end_records (graph_name,note_id,event_json) VALUES (%s,%s,%s)", (self.graph_name,event['note_id'],json.dumps(event)))

    def record_end_record(self, event, replacement=None):
        try:
            self._lock_closures()
            self._execute("INSERT INTO kognos_end_records (graph_name,note_id,event_json) VALUES (%s,%s,%s)", (self.graph_name,event['note_id'],json.dumps(event)))
            if replacement is not None:
                self.validate_embedding_provider()
                self._index_note(replacement)
            self._lock_feed()
            payload = {'_kognos_signal': {k:event[k] for k in ('collection','zones','classification','approval_status','occurred_at')}, 'data':event}
            self._execute("INSERT INTO kognos_signals (graph_name,event_type,payload,created_at) VALUES (%s,%s,%s,%s)", (self.graph_name,'superseded' if replacement else 'ended',json.dumps(payload),datetime.now(timezone.utc).isoformat()))
            self._commit()
        except Exception:
            self.conn.rollback()
            raise

    def stats(self):
        result = self.health()
        meta = dict(self._execute("SELECT key,value FROM kognos_meta WHERE graph_name = %s", (self.graph_name,)).fetchall())
        summary = json.loads(meta['last_sync_summary']) if meta.get('last_sync_summary') else None
        try:
            self.validate_embedding_provider()
        except ValueError:
            result['status'] = 'degraded'
        if self._ledger_error or meta.get('ledger_error') or (summary and summary.get('failed')): result['status'] = 'degraded'
        result.update(fts5_available=False, last_indexed_at=meta.get('last_indexed_at'), backend_name='postgres', last_sync_summary={k: len(v) if isinstance(v, list) else v for k, v in summary.items()} if summary else None)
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
        try:
            self._lock_closures()  # Before the first row write, so the feed lock never precedes it.
            if not ledger_conflict:
                try:  # Read and check again under the lock, so no committed closure is dropped or replaced.
                    records = read_unconflicted_end_records(root, self.get_end_record)
                    replaced = read_replaced_closures(root)
                    # An overlapping sync may have reported a conflict that is gone now.
                    self._ledger_error = None
                    self._execute("DELETE FROM kognos_meta WHERE graph_name=%s AND key=%s", (self.graph_name, 'ledger_error'))
                except ValueError as exc:
                    records, ledger_conflict, self._ledger_error = [], True, str(exc)
                    self._execute("INSERT INTO kognos_meta (graph_name,key,value) VALUES (%s,%s,%s) ON CONFLICT (graph_name,key) DO UPDATE SET value=EXCLUDED.value", (self.graph_name, 'ledger_error', str(exc)))
            meta = dict(self._execute("SELECT key,value FROM kognos_meta WHERE graph_name = %s", (self.graph_name,)).fetchall())
            if meta.get('vault_root') and meta['vault_root'] != str(root): raise ValueError('Index belongs to a different vault; rebuild it first')
            self.validate_embedding_provider()
            if not ledger_conflict:
                known = {row[0] for row in self._execute("SELECT note_id FROM kognos_end_records WHERE graph_name=%s", (self.graph_name,)).fetchall()}
                self.sync_end_records(records)
                self.sync_closure_history(replaced)
            existing = {r[0]: r[1] for r in self._execute("SELECT note_id,content_hash FROM kognos_notes WHERE graph_name = %s", (self.graph_name,)).fetchall()}
            paths = {p.relative_to(root).with_suffix('').as_posix(): p for p in vault_paths(root)}
            summary = dict(added=0, updated=0, removed=0, unchanged=0, failed=[])
            for note_id in sorted(existing.keys() - paths.keys()):
                self._remove_note(note_id)
                summary['removed'] += 1
            for note_id, path in paths.items():
                if ledger_conflict:
                    try:
                        note = load_note(path, root)
                        changed = existing.get(note_id) not in (None, note.content_hash)
                    except Exception:
                        changed = note_id in existing
                    if changed:
                        self._remove_note(note_id)
                        summary['removed'] += 1
                    else:
                        summary['unchanged'] += 1
                    continue
                try:
                    note = load_note(path, root)
                except Exception as exc:
                    self._remove_note(note_id)
                    summary['failed'].append({'path': path.relative_to(root).as_posix(), 'error': str(exc)})
                    continue
                if existing.get(note_id) == note.content_hash and meta.get('parser_version') == PARSER_VERSION:
                    summary['unchanged'] += 1
                else:
                    self._index_note(note)
                    summary['updated' if note_id in existing else 'added'] += 1
            summary['duration_ms'] = round((time.perf_counter() - start) * 1000, 3)
            meta_rows = [('vault_root', str(root)), ('last_indexed_at', datetime.now(timezone.utc).isoformat()), ('last_sync_summary', json.dumps(summary))]
            if not ledger_conflict:
                meta_rows.append(('parser_version', PARSER_VERSION))
            for key, value in meta_rows:
                self._execute("INSERT INTO kognos_meta (graph_name,key,value) VALUES (%s,%s,%s) ON CONFLICT (graph_name,key) DO UPDATE SET value=EXCLUDED.value", (self.graph_name,key,value))
            # Take the feed lock after the metadata rows, in the same order as index_note.
            if not ledger_conflict:
                from kognos.signals import closure_signals_by_note
                closures = closure_signals_by_note(self.list_signals(0, 2**31-1)) if records else {}
                for event in records:
                    self._emit_closure_signal(event, closures)
            self.sync_note_events()
            self._commit()
        except Exception:
            self.conn.rollback()
            self._prepare_session()
            raise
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
                self._execute("UPDATE kognos_signals SET payload=%s WHERE graph_name=%s AND id=%s", (json.dumps(payload), self.graph_name, row['id']))
            return
        self._lock_feed()
        self._execute("INSERT INTO kognos_signals (graph_name,event_type,payload,created_at) VALUES (%s,%s,%s,%s)", (self.graph_name, 'superseded' if event.get('superseding_note_id') else 'ended', json.dumps(payload), datetime.now(timezone.utc).isoformat()))

    incremental_index = sync_vault

    def close(self):
        if self._owned: self.conn.close()
