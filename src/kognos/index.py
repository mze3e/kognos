"""Rebuildable SQLite catalog, full-text, vector and graph indexes."""
from __future__ import annotations

import json
import hashlib
import time
import math
import re
import sqlite3
from collections.abc import Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Protocol

from .embeddings import EmbeddingProvider, HashEmbeddingProvider
from .models import CatalogFilter, NeighbourHit, SearchHit, VaultNote, classification_at_most
from .vault import _instant, load_note, load_vault


def check_fts5_available() -> bool:
    try:
        with sqlite3.connect(":memory:") as conn:
            conn.execute("CREATE VIRTUAL TABLE test USING fts5(content)")
        return True
    except sqlite3.Error:
        return False


class IndexBackend(Protocol):
    def index_note(self, note: VaultNote, embedding: Sequence[float] | None = None) -> None: ...
    def remove_note(self, note_id: str) -> bool: ...
    def search_text(self, query: str, *, limit: int = 10, filters: CatalogFilter | None = None) -> list[SearchHit]: ...
    def search_vector(self, query_vector: Sequence[float], *, limit: int = 10, filters: CatalogFilter | None = None) -> list[SearchHit]: ...
    def filter_catalog(self, filters: CatalogFilter | None = None, *, limit: int = 100) -> list[dict]: ...
    def neighbours(self, note_id: str, *, max_hops: int = 2, relation: str | None = None, direction: str = "out") -> list[NeighbourHit]: ...
    def rebuild_from_vault(self, vault_root: Path | str) -> int: ...
    def sync_vault(self, vault_root: Path | str) -> dict: ...


class SqliteIndex:
    def __init__(self, db_path: Path | str = ":memory:", *, embedding_provider: EmbeddingProvider | None = None, vectorize: bool = False):
        self.embedding_provider = embedding_provider or (HashEmbeddingProvider() if vectorize else None)
        self.db_path = str(db_path)
        self.conn = sqlite3.connect(self.db_path)
        self.conn.row_factory = sqlite3.Row
        self.conn.executescript("""
        CREATE TABLE IF NOT EXISTS notes (note_id TEXT PRIMARY KEY, path TEXT, title TEXT, ontology_class TEXT, collection TEXT, classification TEXT, owner TEXT, source_ref TEXT, approval_status TEXT, retention_date TEXT, supersedes TEXT, content_hash TEXT, valid_from TEXT, valid_to TEXT, recorded_at TEXT, recorded_until TEXT, playbook_key TEXT, version TEXT, published_at TEXT, body TEXT, raw_text TEXT, indexed_at TEXT);
        CREATE TABLE IF NOT EXISTS note_zones (note_id TEXT, zone TEXT);
        CREATE TABLE IF NOT EXISTS sections (note_id TEXT, anchor TEXT, heading TEXT, level INTEGER, classification TEXT, body TEXT);
        CREATE VIRTUAL TABLE IF NOT EXISTS notes_fts USING fts5(note_id UNINDEXED, anchor UNINDEXED, title, collection, body);
        CREATE TABLE IF NOT EXISTS edges (source_id TEXT, target_id TEXT, relation TEXT);
        CREATE INDEX IF NOT EXISTS edges_source ON edges(source_id);
        CREATE INDEX IF NOT EXISTS edges_target ON edges(target_id);
        CREATE TABLE IF NOT EXISTS vectors (note_id TEXT, anchor TEXT, embedding_json TEXT, norm REAL);
        CREATE TABLE IF NOT EXISTS file_metadata (note_id TEXT PRIMARY KEY, mtime_ns INTEGER, size INTEGER, file_hash TEXT);
        CREATE TABLE IF NOT EXISTS metadata (key TEXT PRIMARY KEY, value TEXT);
        CREATE TABLE IF NOT EXISTS proposals (proposal_id TEXT PRIMARY KEY, caller_id TEXT, kind TEXT, payload TEXT, created_at TEXT);
        """)

    def close(self) -> None:
        self.conn.close()

    def _remove(self, note_id: str) -> bool:
        exists = self.conn.execute("DELETE FROM notes WHERE note_id=?", (note_id,)).rowcount > 0
        for table, column in (("note_zones", "note_id"), ("sections", "note_id"), ("notes_fts", "note_id"), ("edges", "source_id"), ("vectors", "note_id"), ("file_metadata", "note_id")):
            self.conn.execute(f"DELETE FROM {table} WHERE {column}=?", (note_id,))
        return exists

    def remove_note(self, note_id: str) -> bool:
        with self.conn:
            return self._remove(note_id)

    def _index(self, note: VaultNote, embedding: Sequence[float] | None = None) -> None:
        self._remove(note.note_id)
        f = note.front_matter
        now = datetime.now(timezone.utc).isoformat()
        self.conn.execute("INSERT INTO notes VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)", (note.note_id, str(note.path), f.title or note.note_id, f.ontology_class, f.collection, f.classification, f.owner, f.source_ref, f.approval_status, f.retention_date, f.supersedes, note.content_hash, f.valid_from, f.valid_to, f.recorded_at, f.recorded_until, f.playbook_key, f.version, f.published_at, note.body, note.raw_text, now))
        self.conn.executemany("INSERT INTO note_zones VALUES (?,?)", [(note.note_id, zone) for zone in f.zones])
        embeddings = None
        if embedding is None and self.embedding_provider and note.sections:
            embeddings = self.embedding_provider.embed_texts([section.body for section in note.sections])
            if len(embeddings) != len(note.sections) or any(len(v) != self.embedding_provider.dimensions for v in embeddings):
                raise ValueError("Embedding provider returned invalid dimensions or count")
        for section_index, section in enumerate(note.sections):
            self.conn.execute("INSERT INTO sections VALUES (?,?,?,?,?,?)", (note.note_id, section.anchor, section.heading, section.level, section.classification, section.body))
            self.conn.execute("INSERT INTO notes_fts VALUES (?,?,?,?,?)", (note.note_id, section.anchor, f.title or note.note_id, f.collection, section.body))
            section_embedding = embedding if embedding is not None else (embeddings[section_index] if embeddings is not None else None)
            if section_embedding is not None:
                vector = [float(x) for x in section_embedding]
                self.conn.execute("INSERT INTO vectors VALUES (?,?,?,?)", (note.note_id, section.anchor, json.dumps(vector), math.sqrt(sum(x*x for x in vector))))
        self.conn.executemany("INSERT INTO edges VALUES (?,?,?)", [(link.source_id, link.target, link.relation) for link in note.links])
        self.conn.execute("INSERT OR REPLACE INTO metadata VALUES ('last_indexed_at',?)", (now,))

    def index_note(self, note: VaultNote, embedding: Sequence[float] | None = None) -> None:
        with self.conn:
            self._index(note, embedding)

    def rebuild_from_vault(self, vault_root: Path | str) -> int:
        root = Path(vault_root)
        if not root.is_dir():
            raise ValueError("Vault root must be an existing directory")
        notes = load_vault(root)
        with self.conn:
            self.conn.execute("DELETE FROM metadata WHERE key IN ('last_sync_summary', 'embedding_model')")
            if self.embedding_provider:
                self.conn.execute("INSERT INTO metadata VALUES ('embedding_model',?)", (self._embedding_signature(),))
            for table in ("notes", "note_zones", "sections", "notes_fts", "edges", "vectors", "file_metadata"):
                self.conn.execute(f"DELETE FROM {table}")
            for note in notes:
                self._index(note)
                self._record_file(note.note_id, note.path)
            self.conn.execute("INSERT OR REPLACE INTO metadata VALUES ('vault_root',?)", (str(root.resolve()),))
            self.conn.execute("INSERT OR REPLACE INTO metadata VALUES ('last_indexed_at',?)", (datetime.now(timezone.utc).isoformat(),))
        return len(notes)

    def _embedding_signature(self) -> str:
        return json.dumps([self.embedding_provider.model_name, self.embedding_provider.dimensions])

    def _record_file(self, note_id: str, path: Path) -> None:
        stat = path.stat()
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        self.conn.execute("INSERT OR REPLACE INTO file_metadata VALUES (?,?,?,?)", (note_id, stat.st_mtime_ns, stat.st_size, digest))

    def sync_vault(self, vault_root: Path | str) -> dict:
        root = Path(vault_root)
        if not root.is_dir():
            raise ValueError("Vault root must be an existing directory")
        root = root.resolve()
        previous_root = self.conn.execute("SELECT value FROM metadata WHERE key='vault_root'").fetchone()
        if previous_root and previous_root[0] != str(root):
            raise ValueError("Index belongs to a different vault; rebuild it first")
        start = time.perf_counter()
        model_row = self.conn.execute("SELECT value FROM metadata WHERE key='embedding_model'").fetchone()
        if model_row and not self.embedding_provider:
            raise ValueError("This index uses embeddings; configure the same provider or rebuild")
        reembed = bool(self.embedding_provider and (not model_row or model_row[0] != self._embedding_signature()))
        paths = {p.relative_to(root).with_suffix("").as_posix(): p for p in sorted(root.rglob("*.md")) if not any(part.startswith(".") for part in p.relative_to(root).parts)}
        existing = {r["note_id"]: dict(r) for r in self.conn.execute("SELECT n.note_id, f.mtime_ns, f.size, f.file_hash FROM notes n LEFT JOIN file_metadata f ON n.note_id=f.note_id")}
        summary = {"added": 0, "updated": 0, "removed": 0, "unchanged": 0}
        with self.conn:
            for note_id in sorted(existing.keys() - paths.keys()):
                self._remove(note_id)
                summary["removed"] += 1
            for note_id, path in paths.items():
                stat = path.stat()
                digest = hashlib.sha256(path.read_bytes()).hexdigest()
                old = existing.get(note_id)
                if old and old["file_hash"] == digest and not reembed:
                    summary["unchanged"] += 1
                    if old["mtime_ns"] != stat.st_mtime_ns or old["size"] != stat.st_size:
                        self._record_file(note_id, path)
                    continue
                note = load_note(path, root)
                self._index(note)
                self._record_file(note_id, path)
                summary["updated" if old else "added"] += 1
            summary["duration_ms"] = round((time.perf_counter() - start) * 1000, 3)
            now = datetime.now(timezone.utc).isoformat()
            if self.embedding_provider:
                self.conn.execute("INSERT OR REPLACE INTO metadata VALUES ('embedding_model',?)", (self._embedding_signature(),))
            self.conn.execute("INSERT OR REPLACE INTO metadata VALUES ('vault_root',?)", (str(root),))
            self.conn.execute("INSERT OR REPLACE INTO metadata VALUES ('last_indexed_at',?)", (now,))
            self.conn.execute("INSERT OR REPLACE INTO metadata VALUES ('last_sync_summary',?)", (json.dumps(summary),))
        return summary

    incremental_index = sync_vault

    def filter_catalog(self, filters: CatalogFilter | None = None, *, limit: int = 100) -> list[dict]:
        f = filters or CatalogFilter()
        result = []
        now = datetime.now(timezone.utc)
        for row in self.conn.execute("SELECT * FROM notes ORDER BY note_id"):
            d = dict(row)
            d["zones"] = [r[0] for r in self.conn.execute("SELECT zone FROM note_zones WHERE note_id=?", (d["note_id"],))]
            if f.collections is not None and d["collection"] not in f.collections: continue
            if f.zones is not None and not set(f.zones).intersection(d["zones"]): continue
            if not classification_at_most(d["classification"], f.max_classification): continue
            statuses = f.approval_statuses if f.approval_statuses is not None else (["approved", "draft", "in_review"] if f.allow_drafts else ["approved"])
            if d["approval_status"] not in statuses: continue
            if f.ontology_class and d["ontology_class"] != f.ontology_class: continue
            if f.owner and d["owner"] != f.owner: continue
            active = True
            for start, end, point in (("valid_from", "valid_to", f.as_of_valid), ("recorded_at", "recorded_until", f.as_of_recorded)):
                t = _instant(point) if point else now
                if (d[start] and _instant(d[start]) > t) or (d[end] and t >= _instant(d[end])):
                    active = False
            if active:
                result.append(d)
                if len(result) >= limit: break
        return result

    def _eligible_sections(self, filters: CatalogFilter | None) -> dict[tuple[str, str], tuple[dict, dict]]:
        f = filters or CatalogFilter()
        records = {r["note_id"]: r for r in self.filter_catalog(f, limit=2**31-1)}
        result = {}
        for row in self.conn.execute("SELECT * FROM sections"):
            section = dict(row)
            note = records.get(section["note_id"])
            if note and classification_at_most(section["classification"], f.max_classification):
                result[(section["note_id"], section["anchor"])] = (note, section)
        return result

    def search_text(self, query: str, *, limit: int = 10, filters: CatalogFilter | None = None) -> list[SearchHit]:
        tokens = re.findall(r"\w+", query, re.UNICODE)
        if not tokens or limit <= 0: return []
        eligible = self._eligible_sections(filters)
        if not eligible: return []
        # Restrict FTS rows in SQL before ordering and limiting by BM25.
        pairs = list(eligible)
        values = ",".join("(?,?)" for _ in pairs)
        params = [v for pair in pairs for v in pair]
        expression = " OR ".join('"' + token.replace('"', '""') + '"' for token in tokens)
        sql = f"WITH permitted(note_id, anchor) AS (VALUES {values}) SELECT notes_fts.note_id, notes_fts.anchor, bm25(notes_fts) AS rank FROM notes_fts JOIN permitted ON notes_fts.note_id=permitted.note_id AND notes_fts.anchor=permitted.anchor WHERE notes_fts MATCH ? ORDER BY rank, notes_fts.note_id, notes_fts.anchor LIMIT ?"
        hits = []
        for row in self.conn.execute(sql, [*params, expression, limit]):
            n, s = eligible[(row[0], row[1])]
            hits.append(SearchHit(n["note_id"], n["path"], s["anchor"], n["title"], s["classification"], n["content_hash"], s["body"], -row[2]))
        return hits

    def search_vector(self, query_vector: Sequence[float], *, limit: int = 10, filters: CatalogFilter | None = None) -> list[SearchHit]:
        vector = [float(x) for x in query_vector]
        norm = math.sqrt(sum(x*x for x in vector))
        if not norm or limit <= 0: return []
        eligible = self._eligible_sections(filters)
        hits = []
        for row in self.conn.execute("SELECT * FROM vectors"):
            pair = eligible.get((row["note_id"], row["anchor"]))
            if not pair: continue
            v = json.loads(row["embedding_json"])
            if len(v) != len(vector) or not row["norm"]: continue
            n, s = pair
            score = sum(a*b for a, b in zip(vector, v)) / (norm * row["norm"])
            hits.append(SearchHit(n["note_id"], n["path"], s["anchor"], n["title"], s["classification"], n["content_hash"], s["body"], score))
        return sorted(hits, key=lambda h: (-h.score, h.note_id, h.anchor))[:limit]

    def neighbours(self, note_id: str, *, max_hops: int = 2, relation: str | None = None, direction: str = "out") -> list[NeighbourHit]:
        if max_hops < 1 or direction not in ("out", "in", "both"):
            raise ValueError("Invalid traversal parameters")
        arcs = []
        if direction in ("out", "both"): arcs.append("SELECT source_id AS src, target_id AS dst, relation FROM edges")
        if direction in ("in", "both"): arcs.append("SELECT target_id AS src, source_id AS dst, relation FROM edges")
        sql = f"""WITH RECURSIVE arcs AS ({' UNION '.join(arcs)}), walk(node, source, rel, hops, path) AS (
          SELECT dst, src, relation, 1, json_array(?, dst) FROM arcs WHERE src=? AND (? IS NULL OR relation=?) AND dst!=?
          UNION ALL
          SELECT a.dst, a.src, a.relation, w.hops+1, json_insert(w.path, '$[#]', a.dst) FROM walk w JOIN arcs a ON a.src=w.node
          WHERE w.hops < ? AND (? IS NULL OR a.relation=?) AND NOT EXISTS (SELECT 1 FROM json_each(w.path) WHERE value=a.dst)
        ) SELECT node, source, rel, MIN(hops) FROM walk GROUP BY node, source, rel ORDER BY MIN(hops), node"""
        rows = self.conn.execute(sql, (note_id, note_id, relation, relation, note_id, max_hops, relation, relation))
        return [NeighbourHit(*row) for row in rows]
