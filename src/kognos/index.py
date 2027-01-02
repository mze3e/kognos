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
from typing import Any, Protocol

from .embeddings import EmbeddingProvider, HashEmbeddingProvider
from .models import CatalogFilter, NeighbourHit, SearchHit, VaultNote, classification_at_most
from .vault import _instant, load_note, vault_paths, extract_links, read_end_records, read_unconflicted_end_records, read_replaced_closures, current_note_events

PARSER_VERSION = "7"


def check_fts5_available() -> bool:
    try:
        with sqlite3.connect(":memory:") as conn:
            conn.execute("CREATE VIRTUAL TABLE test USING fts5(content)")
        return True
    except sqlite3.Error:
        return False


MAX_SEARCH_TERMS = 64


def search_terms(query: str) -> list[str]:
    """Return the first distinct words of a text query.

    Ranking cost grows with the square of the term count once a tokenizer folds
    different spellings together, so the count is capped as well as de-duplicated.
    """
    # Keep the caller's spelling: SQLite cannot fold every letter Python lowercases.
    terms: dict[str, str] = {}
    for token in re.findall(r"[^\W_]+", query, re.UNICODE):
        # Only ASCII case is certainly folded alike by Python and SQLite.
        terms.setdefault(token.lower() if token.isascii() else token, token)
    return list(terms.values())[:MAX_SEARCH_TERMS]


class IndexBackend(Protocol):
    embedding_provider: EmbeddingProvider | None
    remote_max_classification: str | None
    def get_note(self, note_id: str) -> dict[str, Any] | None: ...
    def get_sections(self, note_id: str, anchor: str | None = None) -> list[dict[str, Any]]: ...
    def list_signal_notes(self) -> list[dict[str, Any]]: ...
    def list_signals(self, after_id: int = 0, limit: int = 50) -> list[dict[str, Any]]: ...
    def record_end_record(self, event: dict, replacement: VaultNote | None = None) -> None: ...
    def get_end_record(self, note_id: str) -> dict | None: ...
    def sync_end_records(self, records: list[dict]) -> None: ...
    def get_vault_root(self) -> str | None: ...
    def get_proposal(self, proposal_id: str) -> dict | None: ...
    def emit_signal(self, caller, event_type, payload, collection, zones, classification="internal", approval_status="approved", occurred_at=None):
        from kognos.signals import emit_signal
        return emit_signal(self, caller, event_type, payload, collection, zones, classification, approval_status, occurred_at)

    def record_signal(self, event_type: str, payload: dict[str, Any]) -> int: ...
    def record_proposal(self, proposal_id: str, kind: str, payload: dict[str, Any], submitted_by: str, status: str = "pending") -> dict[str, Any]: ...
    def stats(self) -> dict[str, Any]: ...
    def validate_embedding_provider(self) -> None: ...
    def index_note(self, note: VaultNote, embedding: Sequence[float] | None = None) -> None: ...
    def remove_note(self, note_id: str) -> bool: ...
    def search_text(self, query: str, *, limit: int = 10, filters: CatalogFilter | None = None) -> list[SearchHit]: ...
    def search_vector(self, query_vector: Sequence[float], *, limit: int = 10, filters: CatalogFilter | None = None) -> list[SearchHit]: ...
    def filter_catalog(self, filters: CatalogFilter | None = None, *, limit: int = 100) -> list[dict]: ...
    def neighbours(self, note_id: str, *, max_hops: int = 2, depth: int | None = None, relation: str | None = None, link_types: Sequence[str] | None = None, direction: str = "out", filters: CatalogFilter | None = None) -> list[NeighbourHit]: ...
    def rebuild_from_vault(self, vault_root: Path | str) -> int: ...
    def sync_vault(self, vault_root: Path | str) -> dict: ...


class SqliteIndex:
    def __init__(self, db_path: Path | str = ":memory:", *, embedding_provider: EmbeddingProvider | None = None, vectorize: bool = False, remote_max_classification: str | None = None):
        self.embedding_provider = embedding_provider or (HashEmbeddingProvider() if vectorize else None)
        self.remote_max_classification = remote_max_classification
        if remote_max_classification is not None:
            classification_at_most(remote_max_classification, remote_max_classification)
        self.max_results: int | None = None  # A limit on links and matching lines, for callers who also write notes.
        self.db_path = str(db_path)
        self.conn = sqlite3.connect(self.db_path)
        self.conn.execute("PRAGMA temp_store = MEMORY")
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
        CREATE INDEX IF NOT EXISTS zones_note ON note_zones(note_id);
        CREATE INDEX IF NOT EXISTS sections_note ON sections(note_id);
        CREATE INDEX IF NOT EXISTS vectors_note ON vectors(note_id);
        CREATE TABLE IF NOT EXISTS fts_rows (note_id TEXT, fts_rowid INTEGER);
        CREATE INDEX IF NOT EXISTS fts_rows_note ON fts_rows(note_id);
        CREATE TABLE IF NOT EXISTS end_records (note_id TEXT PRIMARY KEY, valid_to TEXT NOT NULL, recorded_until TEXT NOT NULL, event_json TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS signals (id INTEGER PRIMARY KEY AUTOINCREMENT, event_type TEXT NOT NULL, payload TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS note_events (seq INTEGER PRIMARY KEY AUTOINCREMENT, note_id TEXT NOT NULL, field TEXT NOT NULL, timestamp TEXT NOT NULL, UNIQUE(note_id, field, timestamp));
        CREATE TABLE IF NOT EXISTS note_events_v2 (seq INTEGER PRIMARY KEY AUTOINCREMENT, note_id TEXT NOT NULL, field TEXT NOT NULL, timestamp TEXT NOT NULL, scope TEXT);
        CREATE INDEX IF NOT EXISTS note_events_v2_key ON note_events_v2(note_id, field, timestamp, seq);
        CREATE TABLE IF NOT EXISTS proposals (proposal_id TEXT PRIMARY KEY, caller_id TEXT, kind TEXT, payload TEXT, created_at TEXT);
        """)
        read_columns = lambda: {r[1] for r in self.conn.execute("PRAGMA table_info(edges)")}
        columns = read_columns()
        if not {"classification", "anchor"} <= columns:
            self.conn.execute("BEGIN IMMEDIATE")  # One opener adds the columns; others wait and find them.
            columns = read_columns()
        if "classification" not in columns:
            self.conn.execute("ALTER TABLE edges ADD COLUMN classification TEXT")
            # Old edges have no trustworthy section classification.
            self.conn.execute("DELETE FROM edges")
            self.conn.execute("DELETE FROM metadata WHERE key='parser_version'")
        if "anchor" not in columns:
            self.conn.execute("ALTER TABLE edges ADD COLUMN anchor TEXT")
            self.conn.execute("DELETE FROM edges")
            self.conn.execute("DELETE FROM metadata WHERE key='parser_version'")
        if not self.conn.execute("SELECT 1 FROM fts_rows LIMIT 1").fetchone():
            self.conn.execute("INSERT INTO fts_rows SELECT note_id, rowid FROM notes_fts")
        if not self.conn.execute("SELECT 1 FROM note_events_v2 LIMIT 1").fetchone():
            self.conn.execute("INSERT INTO note_events_v2 (seq,note_id,field,timestamp) SELECT seq,note_id,field,timestamp FROM note_events")
        # Databases from earlier versions hold notes whose events are missing or unscoped.
        # A cursor read before they are completed would skip or replay them.
        self.conn.commit()
        complete = "SELECT 1 FROM metadata WHERE key='note_events_complete'"
        if not self.conn.execute(complete).fetchone():
            self.conn.execute("BEGIN IMMEDIATE")  # One opener completes the events; others wait.
        if not self.conn.execute(complete).fetchone():
            for note in self.list_signal_notes():
                try:
                    self._record_note_events(note)
                except ValueError:
                    pass  # An unreadable stored date must not stop the index from opening.
            self.conn.execute("INSERT INTO metadata VALUES ('note_events_complete','1')")
        self.conn.commit()

    def get_note(self, note_id: str) -> dict[str, Any] | None:
        row = self.conn.execute("SELECT * FROM notes WHERE note_id=?", (note_id,)).fetchone()
        if row is None:
            return None
        result = dict(row)
        result["zones"] = [r[0] for r in self.conn.execute("SELECT zone FROM note_zones WHERE note_id=?", (note_id,))]
        return result

    def get_sections(self, note_id: str, anchor: str | None = None) -> list[dict[str, Any]]:
        return [dict(row) for row in self.conn.execute("SELECT * FROM sections WHERE note_id=? AND (? IS NULL OR anchor=?) ORDER BY rowid", (note_id, anchor, anchor))]

    def list_signal_notes(self) -> list[dict[str, Any]]:
        return [self.get_note(row[0]) for row in self.conn.execute("SELECT note_id FROM notes")]

    def sync_note_events(self):
        for note in self.list_signal_notes():
            self._record_note_events(note)

    def _record_note_events(self, note):
        if not note:
            return
        scope = json.dumps([note.get("collection"), sorted(note.get("zones") or []), note.get("classification"), note.get("approval_status")], separators=(",", ":"))
        for event in current_note_events([note], include_future=True):
            row = self.conn.execute("SELECT scope FROM note_events_v2 WHERE note_id=? AND field=? AND timestamp=? ORDER BY seq DESC LIMIT 1", (event["note_id"], event["field"], event["timestamp"])).fetchone()
            if row and row[0] is None:
                self.conn.execute("UPDATE note_events_v2 SET scope=? WHERE note_id=? AND field=? AND timestamp=? AND scope IS NULL", (scope, event["note_id"], event["field"], event["timestamp"]))
            elif not row or row[0] != scope:
                self.conn.execute("INSERT INTO note_events_v2 (note_id,field,timestamp,scope) VALUES (?,?,?,?)", (event["note_id"], event["field"], event["timestamp"], scope))

    def list_note_events(self, after=0):
        return [dict(row) for row in self.conn.execute("SELECT seq, note_id, field, timestamp, scope FROM note_events_v2 WHERE seq>? ORDER BY seq", (after,))]

    def list_signals(self, after_id: int = 0, limit: int = 50) -> list[dict[str, Any]]:
        rows = self.conn.execute("SELECT * FROM signals WHERE id>? ORDER BY id LIMIT ?", (after_id, limit))
        from .signals import unpack_signal
        return [unpack_signal({**dict(row), "payload": json.loads(row["payload"])}) for row in rows]

    def emit_signal(self, caller, event_type, payload, collection, zones, classification="internal", approval_status="approved", occurred_at=None):
        from .signals import emit_signal
        return emit_signal(self, caller, event_type, payload, collection, zones, classification, approval_status, occurred_at)

    def record_signal(self, event_type: str, payload: dict[str, Any]) -> int:
        from .signals import assert_recordable_signal
        assert_recordable_signal(event_type, payload)
        with self.conn:
            return self.conn.execute("INSERT INTO signals (event_type,payload) VALUES (?,?)", (event_type, json.dumps(payload))).lastrowid

    def record_end_record(self, event, replacement=None):
        with self.conn:
            self.conn.execute("INSERT INTO end_records VALUES (?,?,?,?)", (event["note_id"], event["valid_to"], event["recorded_until"], json.dumps(event)))
            if replacement is not None:
                if self.get_note(replacement.note_id) is not None:
                    raise ValueError("Replacement already exists")
                self.validate_embedding_provider()
                self._index(replacement)
                if self.embedding_provider and self.conn.execute("SELECT 1 FROM vectors LIMIT 1").fetchone():
                    self.conn.execute("INSERT OR REPLACE INTO metadata VALUES ('embedding_model',?)", (self._embedding_signature(),))
            self.conn.execute("INSERT INTO signals (event_type,payload) VALUES (?,?)", ("superseded" if replacement or event.get("superseding_note_id") else "ended", json.dumps({"_kognos_signal": {k: event[k] for k in ("collection", "zones", "classification", "approval_status", "occurred_at")}, "data": event})))

    def get_closures(self, note_id):
        """The current closure and any it replaced; each still limits reads recorded after it."""
        current = self.get_end_record(note_id)
        row = self.conn.execute("SELECT value FROM metadata WHERE key=?", ("closures:" + note_id,)).fetchone()
        return ([current] if current else []) + (json.loads(row[0]) if row else [])

    def _put_closures(self, note_id, events):
        self.conn.execute("INSERT OR REPLACE INTO metadata VALUES (?,?)", ("closures:" + note_id, json.dumps(events)))

    def sync_closure_history(self, history):
        self.conn.execute("DELETE FROM metadata WHERE key LIKE 'closures:%'")
        for note_id, events in history.items():
            self._put_closures(note_id, events)

    def replace_end_record(self, event):
        with self.conn:
            self.conn.execute("BEGIN IMMEDIATE")
            replaced = self.get_closures(event["note_id"])
            if replaced:
                self._put_closures(event["note_id"], [c for i, c in enumerate(replaced) if c not in replaced[:i]])
            self.conn.execute("UPDATE end_records SET valid_to=?, recorded_until=?, event_json=? WHERE note_id=?", (event["valid_to"], event["recorded_until"], json.dumps(event), event["note_id"]))
            self._emit_closure_signal(event)

    def get_end_record(self, note_id):
        row = self.conn.execute("SELECT event_json FROM end_records WHERE note_id=?", (note_id,)).fetchone()
        return json.loads(row[0]) if row else None

    def get_vault_root(self):
        row = self.conn.execute("SELECT value FROM metadata WHERE key='vault_root'").fetchone()
        return row[0] if row else None

    def mark_proposal_applied(self, proposal_id):
        row = self.get_proposal(proposal_id)
        if not row:
            raise ValueError("Proposal unavailable")
        payload = {**row["payload"], "_applied": True}
        with self.conn:
            self.conn.execute("UPDATE proposals SET payload=? WHERE proposal_id=?", (json.dumps(payload), proposal_id))

    def get_proposal(self, proposal_id):
        row = self.conn.execute("SELECT * FROM proposals WHERE proposal_id=?", (proposal_id,)).fetchone()
        if not row: return None
        return {**dict(row), "submitted_by": row["caller_id"], "payload": json.loads(row["payload"])}

    def _closure_signal_exists(self, note_id):
        for row in self.list_signals(0, 2**31-1):
            payload = row.get("payload") if isinstance(row.get("payload"), dict) else {}
            if row.get("event_type") in ("ended", "superseded") and payload.get("note_id") == note_id:
                return True
        return False

    def _emit_closure_signal(self, event, closures=None):
        from .signals import closure_signals_by_note, announces
        note = self.get_note(event["note_id"]) or {}
        envelope = {k: event.get(k) or note.get(k) for k in ("collection", "zones", "classification", "approval_status", "occurred_at")}
        if not envelope.get("occurred_at"):
            envelope["occurred_at"] = event.get("recorded_until")
        envelope.setdefault("approval_status", "approved")
        payload = json.dumps({"_kognos_signal": envelope, "data": event})
        if closures is None:
            closures = closure_signals_by_note(self.list_signals(0, 2**31-1))
        row = closures.get(event['note_id'])
        if row and announces(row, event):
            if not row.get('collection') and envelope.get('collection'):
                self.conn.execute("UPDATE signals SET payload=? WHERE id=?", (payload, row['id']))
            return
        self.conn.execute("INSERT INTO signals (event_type,payload) VALUES (?,?)", ("superseded" if event.get("superseding_note_id") else "ended", payload))

    def sync_end_records(self, records):
        with self.conn:
            self.conn.execute("DELETE FROM end_records")
            self.conn.executemany("INSERT INTO end_records VALUES (?,?,?,?)", [(e["note_id"], e["valid_to"], e["recorded_until"], json.dumps(e)) for e in records])

    def record_proposal(self, proposal_id: str, kind: str, payload: dict[str, Any], submitted_by: str, status: str = "pending") -> dict[str, Any]:
        if status != "pending":
            raise ValueError("The proposals table only supports pending proposals")
        created_at = datetime.now(timezone.utc).isoformat()
        with self.conn:
            self.conn.execute("INSERT INTO proposals VALUES (?,?,?,?,?)", (proposal_id, submitted_by, kind, json.dumps(payload), created_at))
        return {"proposal_id": proposal_id, "kind": kind, "payload": payload, "submitted_by": submitted_by, "status": status, "created_at": created_at}

    def stats(self) -> dict[str, Any]:
        metadata = dict(self.conn.execute("SELECT key,value FROM metadata"))
        summary = json.loads(metadata["last_sync_summary"]) if metadata.get("last_sync_summary") else None
        try:
            self.validate_embedding_provider()
            vector_ok = True
        except ValueError:
            vector_ok = False
        fts = check_fts5_available()
        counts = {f"{name[:-1]}_count": self.conn.execute(f"SELECT count(*) FROM {name}").fetchone()[0] for name in ("notes", "sections", "edges", "vectors")}
        return {"status": "ok" if fts and vector_ok and not metadata.get("ledger_error") and not (summary and summary.get("failed")) else "degraded", "fts5_available": fts, "sqlite_version": sqlite3.sqlite_version, **counts, "last_indexed_at": metadata.get("last_indexed_at"), "backend": "sqlite", "backend_name": "sqlite", "last_sync_summary": {k: (len(v) if isinstance(v, list) else v) for k, v in summary.items()} if summary else None}

    def close(self) -> None:
        self.conn.close()

    def _remove(self, note_id: str) -> bool:
        self.conn.execute("DELETE FROM metadata WHERE key=?", ("retry:" + note_id,))
        exists = self.conn.execute("DELETE FROM notes WHERE note_id=?", (note_id,)).rowcount > 0
        self.conn.execute("DELETE FROM notes_fts WHERE rowid IN (SELECT fts_rowid FROM fts_rows WHERE note_id=?)", (note_id,))
        self.conn.execute("DELETE FROM fts_rows WHERE note_id=?", (note_id,))
        for table, column in (("note_zones", "note_id"), ("sections", "note_id"), ("edges", "source_id"), ("vectors", "note_id"), ("file_metadata", "note_id")):
            self.conn.execute(f"DELETE FROM {table} WHERE {column}=?", (note_id,))
        return exists

    def remove_note(self, note_id: str) -> bool:
        with self.conn:
            removed = self._remove(note_id)
            if not self.conn.execute("SELECT 1 FROM vectors LIMIT 1").fetchone():
                self.conn.execute("DELETE FROM metadata WHERE key='embedding_model'")
            return removed

    def _index(self, note: VaultNote, embedding: Sequence[float] | None = None) -> None:
        self._remove(note.note_id)
        f = note.front_matter
        now = datetime.now(timezone.utc).isoformat()
        self.conn.execute("INSERT INTO notes VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)", (note.note_id, str(note.path), f.title or note.note_id, f.ontology_class, f.collection, f.classification, f.owner, f.source_ref, f.approval_status, f.retention_date, f.supersedes, note.content_hash, f.valid_from, f.valid_to, f.recorded_at, f.recorded_until, f.playbook_key, f.version, f.published_at, note.body, note.raw_text, now))
        self.conn.executemany("INSERT INTO note_zones VALUES (?,?)", [(note.note_id, zone) for zone in f.zones])
        embeddings = {}
        if embedding is None and self.embedding_provider:
            local = getattr(self.embedding_provider, "is_local", False) is True
            allowed = [(i, section) for i, section in enumerate(note.sections)
                       if (section.heading.strip() or section.body.strip()) and (local or (f.approval_status == "approved"
                       and self.remote_max_classification is not None
                       and classification_at_most(section.classification, self.remote_max_classification)))]
            if allowed:
                values = self.embedding_provider.embed_texts([(section.heading + "\n" + section.body).strip() for _, section in allowed])
                if len(values) != len(allowed):
                    raise ValueError("Embedding provider returned invalid count")
                embeddings = {i: self._validate_vector(v, self.embedding_provider.dimensions) for (i, _), v in zip(allowed, values)}
        for section_index, section in enumerate(note.sections):
            self.conn.execute("INSERT INTO sections VALUES (?,?,?,?,?,?)", (note.note_id, section.anchor, section.heading, section.level, section.classification, section.body))
            cur = self.conn.execute("INSERT INTO notes_fts VALUES (?,?,?,?,?)", (note.note_id, section.anchor, f.title or note.note_id, f.collection, section.heading + " " + section.body))
            self.conn.execute("INSERT INTO fts_rows VALUES (?,?)", (note.note_id, cur.lastrowid))
            section_embedding = embedding if embedding is not None else embeddings.get(section_index)
            if section_embedding is not None:
                vector = self._validate_vector(section_embedding, self.embedding_provider.dimensions if self.embedding_provider else None)
                self.conn.execute("INSERT INTO vectors VALUES (?,?,?,?)", (note.note_id, section.anchor, json.dumps(vector), math.sqrt(sum(x*x for x in vector))))
            links = extract_links(section.body, note.note_id)
            self.conn.executemany("INSERT INTO edges (source_id,target_id,relation,classification,anchor) VALUES (?,?,?,?,?)", [(link.source_id, link.target, link.relation, section.classification, section.anchor) for link in links])
        if f.supersedes:
            link = extract_links("", note.note_id, f.supersedes)[0]
            self.conn.execute("INSERT INTO edges (source_id,target_id,relation,classification,anchor) VALUES (?,?,?,?,?)", (link.source_id, link.target, link.relation, f.classification, "__preamble__"))
        self._record_note_events(self.get_note(note.note_id))
        self.conn.execute("INSERT OR REPLACE INTO metadata VALUES ('last_indexed_at',?)", (now,))

    def index_note(self, note: VaultNote, embedding: Sequence[float] | None = None) -> None:
        if self.conn.execute("SELECT 1 FROM vectors WHERE note_id != ? LIMIT 1", (note.note_id,)).fetchone():
            self.validate_embedding_provider()
        with self.conn:
            self._index(note, embedding)
            if self.embedding_provider and self.conn.execute("SELECT 1 FROM vectors LIMIT 1").fetchone():
                self.conn.execute("INSERT OR REPLACE INTO metadata VALUES ('embedding_model',?)", (self._embedding_signature(),))
            elif not self.conn.execute("SELECT 1 FROM vectors LIMIT 1").fetchone() or embedding is not None:
                self.conn.execute("DELETE FROM metadata WHERE key='embedding_model'")

    @staticmethod
    def _validate_vector(vector, dimensions=None):
        values = [float(x) for x in vector]
        if not values or (dimensions is not None and len(values) != dimensions) or not all(math.isfinite(x) for x in values):
            raise ValueError("Invalid vector dimensions or non-finite values")
        return values

    def _embedding_signature(self):
        provider = self.embedding_provider
        return json.dumps([provider.model_name, provider.dimensions])

    def validate_embedding_provider(self):
        if not self.conn.execute("SELECT 1 FROM vectors LIMIT 1").fetchone():
            return
        row = self.conn.execute("SELECT value FROM metadata WHERE key='embedding_model'").fetchone()
        if not row or not self.embedding_provider or row[0] != self._embedding_signature():
            raise ValueError("Stored vectors require the matching embedding provider and dimensions")

    def _validated_ledger(self, root, *, accept_vault=False):
        try:
            records = read_end_records(root)
            if not accept_vault:
                for event in records:
                    existing = self.get_end_record(event["note_id"])
                    if existing and existing != event:
                        from .vault import read_end_record_history
                        if existing not in read_end_record_history(root).get(event["note_id"], []):
                            raise ValueError("Conflicting end records")
        except Exception as exc:
            with self.conn:
                self.conn.execute("INSERT OR REPLACE INTO metadata VALUES ('ledger_error',?)", (str(exc),))
            raise ValueError("Invalid closure ledger") from exc
        with self.conn:
            self.conn.execute("DELETE FROM metadata WHERE key='ledger_error'")
        return records

    def rebuild_from_vault(self, vault_root: Path | str, *, drop_vectors: bool = False) -> int:
        if self.conn.execute("SELECT 1 FROM vectors LIMIT 1").fetchone() and not drop_vectors:
            self.validate_embedding_provider()
        root = Path(vault_root).resolve()
        if not root.is_dir():
            raise ValueError("Vault root must be an existing directory")
        self._validated_ledger(root, accept_vault=True)
        with self.conn:
            for table in ("notes", "note_zones", "sections", "notes_fts", "fts_rows", "edges", "vectors", "file_metadata", "end_records"):
                self.conn.execute(f"DELETE FROM {table}")
            self.conn.execute("DELETE FROM metadata WHERE key IN ('last_sync_summary', 'embedding_model', 'hash_dimensions', 'parser_version', 'vault_root') OR key LIKE 'retry:%' OR key LIKE 'closures:%'")
        try:
            summary = self.sync_vault(root)
            if summary["failed"]:
                raise ValueError(f"Rebuild failed for {len(summary['failed'])} file(s)")
        except Exception as exc:
            with self.conn:
                self.conn.execute("INSERT OR REPLACE INTO metadata VALUES ('ledger_error', ?)", (str(exc),))
            raise
        return summary["added"]

    def _record_file(self, note_id, stat, data):
        self.conn.execute("INSERT OR REPLACE INTO file_metadata VALUES (?,?,?,?)", (note_id, stat.st_mtime_ns, len(data), hashlib.sha256(data).hexdigest()))

    def sync_vault(self, vault_root: Path | str) -> dict:
        root = Path(vault_root).resolve()
        if not root.is_dir():
            raise ValueError("Vault root must be an existing directory")
        previous_root = self.conn.execute("SELECT value FROM metadata WHERE key='vault_root'").fetchone()
        if previous_root and previous_root[0] != str(root):
            raise ValueError("Index belongs to a different vault; rebuild it first")
        try:
            end_records = self._validated_ledger(root)
        except ValueError:
            end_records = None
        start = time.perf_counter()
        model_row = self.conn.execute("SELECT value FROM metadata WHERE key='embedding_model'").fetchone()
        if model_row and not self.embedding_provider and self.conn.execute("SELECT 1 FROM vectors LIMIT 1").fetchone():
            raise ValueError("This index uses embeddings; configure the same provider or rebuild")
        has_vectors = bool(self.conn.execute("SELECT 1 FROM vectors LIMIT 1").fetchone())
        if self.embedding_provider and has_vectors and not model_row:
            raise ValueError("Stored vectors have no embedding signature; rebuild explicitly before enabling a provider")
        reembed = bool(self.embedding_provider and ((model_row and model_row[0] != self._embedding_signature()) or (not model_row and not has_vectors)))
        version = self.conn.execute("SELECT value FROM metadata WHERE key='parser_version'").fetchone()
        reparse = not version or version[0] != PARSER_VERSION
        summary = {"added": 0, "updated": 0, "removed": 0, "unchanged": 0, "failed": []}
        model_changed = bool(self.embedding_provider and model_row and model_row[0] != self._embedding_signature())
        refresh_failed = False
        # Notes whose last re-index failed are retried on their own.
        retry = {r[0][len("retry:"):] for r in self.conn.execute("SELECT key FROM metadata WHERE key LIKE 'retry:%'")}
        with self.conn:
            self.conn.execute("BEGIN IMMEDIATE")
            paths = {p.relative_to(root).with_suffix("").as_posix(): p for p in vault_paths(root)}
            existing = {r["note_id"]: dict(r) for r in self.conn.execute("SELECT n.note_id, f.mtime_ns, f.size, f.file_hash FROM notes n LEFT JOIN file_metadata f ON n.note_id=f.note_id")}
            ledger_conflict = end_records is None
            if not ledger_conflict:
                try:  # Read and check again under the write lock, so no committed closure is dropped or replaced.
                    end_records = read_unconflicted_end_records(root, self.get_end_record)
                    replaced = read_replaced_closures(root)
                    # An overlapping sync may have reported a conflict that is gone now.
                    self.conn.execute("DELETE FROM metadata WHERE key='ledger_error'")
                except Exception as exc:
                    end_records, ledger_conflict = [], True
                    self.conn.execute("INSERT OR REPLACE INTO metadata VALUES ('ledger_error',?)", (str(exc),))
            if not ledger_conflict:
                self.sync_closure_history(replaced)
                ledger_ids = {event["note_id"] for event in end_records}
                for row in self.conn.execute("SELECT note_id FROM end_records").fetchall():
                    if row[0] not in ledger_ids:
                        self.conn.execute("DELETE FROM end_records WHERE note_id=?", (row[0],))
                for event in end_records:
                    existing_end = self.get_end_record(event["note_id"])
                    if existing_end and existing_end != event:  # Checked against the history above.
                        self.conn.execute("UPDATE end_records SET valid_to=?, recorded_until=?, event_json=? WHERE note_id=?", (event["valid_to"], event["recorded_until"], json.dumps(event), event["note_id"]))
                    elif not existing_end:
                        self.conn.execute("INSERT INTO end_records VALUES (?,?,?,?)", (event["note_id"], event["valid_to"], event["recorded_until"], json.dumps(event)))

            for note_id in sorted(existing.keys() - paths.keys()):
                self._remove(note_id)
                summary["removed"] += 1
            for note_id, path in paths.items():
                if ledger_conflict:
                    old = existing.get(note_id)
                    try:
                        digest = hashlib.sha256(path.read_bytes()).hexdigest()
                    except Exception:
                        digest = None
                    stored = self.conn.execute("SELECT content_hash FROM notes WHERE note_id=?", (note_id,)).fetchone()
                    changed = digest is None
                    if not changed:
                        try:
                            changed = stored is None or stored[0] != load_note(path, root).content_hash
                        except Exception:
                            changed = True
                    if old and changed:
                        self._remove(note_id)
                        summary["removed"] += 1
                    else:
                        summary["unchanged"] += 1
                    continue
                old = existing.get(note_id)
                refresh_only = False
                try:
                    data = path.read_bytes()
                    stat = path.stat()
                    digest = hashlib.sha256(data).hexdigest()
                    # Notes inserted by callers lack file metadata. Compare their original bytes.
                    if old and not old["file_hash"]:
                        raw = self.conn.execute("SELECT raw_text FROM notes WHERE note_id=?", (note_id,)).fetchone()[0]
                        old["file_hash"] = hashlib.sha256(raw.encode()).hexdigest()
                    if old and old["file_hash"] == digest and not reembed and not reparse and note_id not in retry:
                        summary["unchanged"] += 1
                        self._record_file(note_id, stat, data)
                        continue
                    note = load_note(path, root, data=data)
                    # Same bytes that still parse: only the parser or the embedding model moved on.
                    refresh_only = bool(old and old["file_hash"] == digest)
                    preserved = []
                    if old and old["file_hash"] == digest and not self.embedding_provider and not model_row:
                        preserved = [tuple(row) for row in self.conn.execute("SELECT note_id, anchor, embedding_json, norm FROM vectors WHERE note_id=?", (note_id,))]
                    self.conn.execute("SAVEPOINT index_file")
                    try:
                        self._index(note)
                        anchors = {section.anchor for section in note.sections}
                        self.conn.executemany("INSERT INTO vectors VALUES (?,?,?,?)", [row for row in preserved if row[1] in anchors])
                        self._record_file(note_id, stat, data)
                        self.conn.execute("RELEASE index_file")
                    except Exception:
                        self.conn.execute("ROLLBACK TO index_file")
                        self.conn.execute("RELEASE index_file")
                        raise
                    summary["updated" if old else "added"] += 1
                except Exception as exc:
                    if refresh_only:
                        refresh_failed = refresh_failed or reparse
                        if model_changed:  # Vectors of the old model must not be searched as the new one.
                            self.conn.execute("DELETE FROM vectors WHERE note_id=?", (note_id,))
                        self.conn.execute("INSERT OR REPLACE INTO metadata VALUES (?,'1')", ("retry:" + note_id,))
                    else:
                        self._remove(note_id)
                    summary["failed"].append({"path": path.relative_to(root).as_posix(), "error": str(exc)})
            if not ledger_conflict:
                from .signals import closure_signals_by_note
                closures = closure_signals_by_note(self.list_signals(0, 2**31-1)) if end_records else {}
                for event in end_records:
                    self._emit_closure_signal(event, closures)
            summary["duration_ms"] = round((time.perf_counter() - start) * 1000, 3)
            if self.embedding_provider and not ledger_conflict:
                self.conn.execute("INSERT OR REPLACE INTO metadata VALUES ('embedding_model',?)", (self._embedding_signature(),))
                if isinstance(self.embedding_provider, HashEmbeddingProvider):
                    self.conn.execute("INSERT OR REPLACE INTO metadata VALUES ('hash_dimensions',?)", (str(self.embedding_provider.dimensions),))
            if not self.conn.execute("SELECT 1 FROM vectors LIMIT 1").fetchone():
                self.conn.execute("DELETE FROM metadata WHERE key='embedding_model'")
            meta_rows = [("vault_root", str(root)), ("last_indexed_at", datetime.now(timezone.utc).isoformat()), ("last_sync_summary", json.dumps(summary))]
            if not ledger_conflict and not refresh_failed:
                meta_rows.append(("parser_version", PARSER_VERSION))
            for key, value in meta_rows:
                self.conn.execute("INSERT OR REPLACE INTO metadata VALUES (?,?)", (key, value))
        if ledger_conflict:
            raise ValueError("Invalid closure ledger")
        with self.conn:
            self.sync_note_events()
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
            from .vault import parse_front_matter
            try:
                extra = parse_front_matter(d["raw_text"])[0]
            except ValueError:
                continue  # Hide a note that no longer parses; do not fail the whole read.
            expiry = extra.get("expires_at")
            try:
                if extra.get("run_id") and not expiry and not extra.get("source_ref") and not extra.get("verifier") and not extra.get("knowledge_lead_approval"): continue
                if expiry and _instant(expiry) <= now: continue
            except (ValueError, TypeError):
                continue
            active = True
            recorded_point = _instant(f.as_of_recorded) if f.as_of_recorded else now
            for closure in self.get_closures(d["note_id"]):
                if recorded_point < _instant(closure["recorded_until"]):
                    continue
                if not d["valid_to"] or _instant(closure["valid_to"]) < _instant(d["valid_to"]):
                    d["valid_to"] = closure["valid_to"]
                # Preserve earlier valid-time history after the closure is recorded.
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
        records = getattr(f, "_catalog_snapshot", None)
        if records is None:
            records = {r["note_id"]: r for r in self.filter_catalog(f, limit=2**31-1)}
        result = {}
        for row in self.conn.execute("SELECT * FROM sections"):
            section = dict(row)
            note = records.get(section["note_id"])
            if note and classification_at_most(section["classification"], f.max_classification):
                result[(section["note_id"], section["anchor"])] = (note, section)
        return result

    def search_text(self, query: str, *, limit: int = 10, filters: CatalogFilter | None = None) -> list[SearchHit]:
        tokens = search_terms(query)
        if not tokens or limit <= 0: return []
        eligible = self._eligible_sections(filters)
        if not eligible: return []
        expression = " OR ".join('"' + token.replace('"', '""') + '"' for token in tokens)
        # BM25 uses corpus-wide statistics even when SQL filters its results.
        # Build the ranking corpus from the authorized snapshot only.
        hits = []
        # Short circuit misses without reading bodies or scoring the global index.
        candidates = self.conn.execute(
            "SELECT note_id, anchor FROM notes_fts WHERE notes_fts MATCH ?", (expression,))
        try:
            if not any((row[0], row[1]) in eligible for row in candidates):
                return []
        finally:
            candidates.close()
        # A cancelled SQLite write can roll back even an enclosing savepoint.
        # Keep all scratch writes off the caller's (possibly read-only) connection.
        ranking = sqlite3.connect(":memory:")
        try:
            ranking.execute("PRAGMA temp_store = MEMORY")
            ranking.execute("CREATE VIRTUAL TABLE temp.scoped USING fts5(note_id UNINDEXED, anchor UNINDEXED, title, collection, body)")
            ranking.executemany("INSERT INTO temp.scoped VALUES (?,?,?,?,?)", (
                (note_id, anchor, note["title"] or note_id, note["collection"],
                 section["heading"] + " " + section["body"])
                for (note_id, anchor), (note, section) in eligible.items()
            ))
            rows = ranking.execute(
                "SELECT note_id, anchor, bm25(scoped) AS rank FROM temp.scoped WHERE scoped MATCH ? "
                "ORDER BY rank, note_id, anchor LIMIT ?", (expression, min(limit, len(eligible))))
            for note_id, anchor, rank in rows:
                note, section = eligible[note_id, anchor]
                hits.append(SearchHit(note_id, note["path"], anchor, note["title"],
                                      section["classification"], note["content_hash"], section["body"], -rank))
        finally:
            ranking.close()
        return hits

    def search_vector(self, query_vector: Sequence[float], *, limit: int = 10, filters: CatalogFilter | None = None, min_score: float = 0.0) -> list[SearchHit]:
        if not math.isfinite(min_score): raise ValueError("Invalid minimum score")
        dimensions = self.embedding_provider.dimensions if self.embedding_provider else None
        if dimensions is None:
            row = self.conn.execute("SELECT embedding_json FROM vectors LIMIT 1").fetchone()
            dimensions = len(json.loads(row[0])) if row else None
        vector = self._validate_vector(query_vector, dimensions)
        norm = math.sqrt(sum(x*x for x in vector))
        if not norm or limit <= 0: return []
        eligible = self._eligible_sections(filters)
        hits = []
        for row in self.conn.execute("SELECT * FROM vectors"):
            pair = eligible.get((row["note_id"], row["anchor"]))
            if not pair: continue
            v = json.loads(row["embedding_json"])
            if len(v) != len(vector): raise ValueError("Vector dimension mismatch")
            if not row["norm"]: continue
            n, s = pair
            score = sum(a*b for a, b in zip(vector, v)) / (norm * row["norm"])
            if score > 0.0 and score >= min_score:
                hits.append(SearchHit(n["note_id"], n["path"], s["anchor"], n["title"], s["classification"], n["content_hash"], s["body"], score))
        return sorted(hits, key=lambda h: (-h.score, h.note_id, h.anchor))[:limit]

    def neighbours(self, note_id: str, *, max_hops: int = 2, depth: int | None = None, max_depth: int = 5, relation: str | None = None, link_types: Sequence[str] | None = None, edge_types: Sequence[str] | None = None, direction: str = "out", filters: CatalogFilter | None = None) -> list[NeighbourHit]:
        from collections import deque
        hops = max_hops if depth is None else depth
        if not isinstance(hops, int) or isinstance(hops, bool) or not isinstance(max_depth, int) or max_depth < 1 or max_depth > 5 or hops < 1 or hops > max_depth or direction not in ("out", "in", "both"):
            raise ValueError("Invalid traversal parameters")
        f = filters if filters is not None else CatalogFilter(max_classification="public")
        records = getattr(f, "_catalog_snapshot", None)
        if records is None:
            records = {r["note_id"]: r for r in self.filter_catalog(f, limit=2**31-1)}
        if note_id not in records:
            return []
        allowed = {link_types} if isinstance(link_types, str) else set(link_types) if link_types is not None else None
        if edge_types is not None:
            allowed = set(edge_types) if allowed is None else allowed.intersection(edge_types)
        if relation is not None:
            allowed = {relation} if allowed is None else allowed.intersection({relation})
        arcs = {}
        for row in self.conn.execute(f"SELECT {'' if self.max_results is None else 'DISTINCT '}* FROM edges ORDER BY source_id, target_id, relation, anchor"):
            e = dict(row)
            if allowed is not None and e["relation"] not in allowed:
                continue
            if (not e["classification"] or not classification_at_most(e["classification"], f.max_classification) or e["source_id"] not in records or e["target_id"] not in records):
                continue
            if direction in ("out", "both"):
                arcs.setdefault(e["source_id"], []).append((e["target_id"], e))
            if direction in ("in", "both"):
                arcs.setdefault(e["target_id"], []).append((e["source_id"], e))
        queue = deque([(note_id, [note_id], [])])
        seen = {note_id}
        pairs: dict = {}
        result = []
        while queue:
            node, path, edges = queue.popleft()
            if len(edges) >= hops:
                continue
            for target, edge in sorted(arcs.get(node, []), key=lambda item: (item[0], item[1]["relation"], item[1]["anchor"] or "")):
                if target in path:
                    continue
                if self.max_results is not None:
                    pairs[node, target] = pairs.get((node, target), 0) + 1
                    if pairs[node, target] > 3:
                        continue  # Many links from one note must not push the others out.
                    if len(result) >= self.max_results:
                        return result  # The nearest notes come first.
                first_visit = target not in seen
                seen.add(target)
                new_path = path + [target]
                new_edges = edges + [{"source_id": edge["source_id"], "target_id": edge["target_id"], "relation": edge["relation"], "anchor": edge["anchor"], "classification": edge["classification"]}]
                citations = []
                for item in new_edges:
                    source = records.get(item["source_id"])
                    if source:
                        citation = {key: source.get(key) for key in ("note_id", "path", "title", "content_hash", "source_ref", "approval_status", "valid_from", "valid_to", "recorded_at", "recorded_until")}
                        front_matter = item["relation"] == "supersedes" and item["anchor"] == "__preamble__"
                        citation.update(section_anchor=None if front_matter else item["anchor"], source_kind="front_matter" if front_matter else "section", classification=item["classification"])
                        citations.append(citation)
                result.append(NeighbourHit(target, node, edge["relation"], len(new_edges), new_path, new_edges, citations))
                if first_visit:
                    queue.append((target, new_path, new_edges))
        return result


SqliteIndexBackend = SqliteIndex
