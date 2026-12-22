"""Durable entity registry with explicit ambiguity and auditable changes."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import json
import sqlite3
import unicodedata
from uuid import uuid4


def normalize_name(value: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", value).casefold().split())


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


@dataclass
class Resolution:
    status: str
    entity_id: str | None = None
    candidates: tuple[str, ...] = ()


class EntityRegistry:
    def __init__(self, db_path: str):
        self.conn = sqlite3.connect(db_path)
        self.conn.row_factory = sqlite3.Row
        self.conn.executescript("""
        CREATE TABLE IF NOT EXISTS entity_registry (id TEXT PRIMARY KEY, name TEXT NOT NULL, ontology_class TEXT NOT NULL, provenance TEXT NOT NULL, redirect TEXT REFERENCES entity_registry(id));
        CREATE TABLE IF NOT EXISTS entity_aliases (entity_id TEXT NOT NULL REFERENCES entity_registry(id), alias TEXT NOT NULL, lookup_key TEXT NOT NULL, UNIQUE(entity_id, lookup_key));
        CREATE INDEX IF NOT EXISTS entity_alias_lookup ON entity_aliases(lookup_key);
        CREATE TABLE IF NOT EXISTS entity_events (event_id TEXT PRIMARY KEY, kind TEXT NOT NULL, entity_id TEXT NOT NULL, other_id TEXT, details TEXT NOT NULL, timestamp TEXT NOT NULL);
        """)
        self.conn.execute("PRAGMA foreign_keys=ON")

    def close(self):
        self.conn.close()

    def canonical_id(self, entity_id: str) -> str:
        seen = set()
        while True:
            if entity_id in seen:
                raise ValueError("Entity redirect cycle")
            seen.add(entity_id)
            row = self.conn.execute("SELECT redirect FROM entity_registry WHERE id=?", (entity_id,)).fetchone()
            if not row:
                raise ValueError("Unknown entity")
            if not row[0]:
                return entity_id
            entity_id = row[0]

    def create(self, name: str, ontology_class: str, *, aliases: list[str] | None = None, provenance: dict | None = None, entity_id: str | None = None) -> str:
        if not normalize_name(name) or not ontology_class:
            raise ValueError("Name and ontology class are required")
        entity_id = entity_id or str(uuid4())
        with self.conn:
            self.conn.execute("INSERT INTO entity_registry VALUES (?, ?, ?, ?, NULL)", (entity_id, name, ontology_class, json.dumps(provenance or {}, sort_keys=True)))
            for alias in [name, *(aliases or [])]:
                self._alias(entity_id, alias)
            self._event("create", entity_id, None, {"name": name, "provenance": provenance or {}})
        return entity_id

    def _alias(self, entity_id: str, alias: str):
        key = normalize_name(alias)
        if not key:
            raise ValueError("Empty alias")
        self.conn.execute("INSERT OR IGNORE INTO entity_aliases VALUES (?, ?, ?)", (entity_id, alias, key))

    def add_alias(self, entity_id: str, alias: str):
        entity_id = self.canonical_id(entity_id)
        with self.conn:
            self._alias(entity_id, alias)
            self._event("alias", entity_id, None, {"alias": alias})

    def resolve(self, mention: str, ontology_class: str | None = None) -> Resolution:
        rows = self.conn.execute("SELECT e.id FROM entity_aliases a JOIN entity_registry e ON e.id=a.entity_id WHERE a.lookup_key=? AND (? IS NULL OR e.ontology_class=?)", (normalize_name(mention), ontology_class, ontology_class)).fetchall()
        ids = tuple(sorted({self.canonical_id(row[0]) for row in rows}))
        return Resolution("matched" if len(ids) == 1 else "ambiguous" if ids else "unmatched", ids[0] if len(ids) == 1 else None, ids)

    def get(self, entity_id: str) -> dict:
        entity_id = self.canonical_id(entity_id)
        row = self.conn.execute("SELECT * FROM entity_registry WHERE id=?", (entity_id,)).fetchone()
        result = dict(row)
        result["provenance"] = json.loads(result["provenance"])
        result["aliases"] = [r[0] for r in self.conn.execute("SELECT alias FROM entity_aliases WHERE entity_id=? ORDER BY lookup_key", (entity_id,))]
        return result

    def _event(self, kind: str, entity_id: str, other_id: str | None, details: dict):
        self.conn.execute("INSERT INTO entity_events VALUES (?, ?, ?, ?, ?, ?)", (str(uuid4()), kind, entity_id, other_id, json.dumps(details, sort_keys=True), _now()))

    def merge(self, canonical_id: str, merged_id: str):
        canonical_id, merged_id = self.canonical_id(canonical_id), self.canonical_id(merged_id)
        if canonical_id == merged_id:
            raise ValueError("Cannot merge an entity into itself")
        if self.get(canonical_id)["ontology_class"] != self.get(merged_id)["ontology_class"]:
            raise ValueError("Cannot merge different ontology classes")
        with self.conn:
            aliases = [r[0] for r in self.conn.execute("SELECT alias FROM entity_aliases WHERE entity_id=?", (merged_id,))]
            for alias in aliases:
                self._alias(canonical_id, alias)
            self.conn.execute("DELETE FROM entity_aliases WHERE entity_id=?", (merged_id,))
            self.conn.execute("UPDATE entity_registry SET redirect=? WHERE id=?", (canonical_id, merged_id))
            self._event("merge", canonical_id, merged_id, {"aliases": aliases})

    def split(self, entity_id: str, name: str, aliases: list[str], *, provenance: dict | None = None, new_id: str | None = None) -> str:
        entity_id = self.canonical_id(entity_id)
        original = self.get(entity_id)
        keys = {normalize_name(x) for x in aliases}
        if not keys or not keys <= {normalize_name(x) for x in original["aliases"]} or normalize_name(name) not in keys:
            raise ValueError("Split name and aliases must belong to the original entity")
        if normalize_name(original["name"]) in keys:
            raise ValueError("Cannot migrate the original primary name")
        new_id = new_id or str(uuid4())
        with self.conn:
            self.conn.execute("INSERT INTO entity_registry VALUES (?, ?, ?, ?, NULL)", (new_id, name, original["ontology_class"], json.dumps(provenance or {}, sort_keys=True)))
            moved = []
            for key in sorted(keys):
                row = self.conn.execute("SELECT alias FROM entity_aliases WHERE entity_id=? AND lookup_key=?", (entity_id, key)).fetchone()
                moved.append(row[0])
                self.conn.execute("DELETE FROM entity_aliases WHERE entity_id=? AND lookup_key=?", (entity_id, key))
                self._alias(new_id, row[0])
            self._event("split", entity_id, new_id, {"aliases": moved, "provenance": provenance or {}})
        return new_id

    def history(self, entity_id: str) -> list[dict]:
        rows = self.conn.execute("SELECT * FROM entity_events WHERE entity_id=? OR other_id=? ORDER BY rowid", (entity_id, entity_id))
        return [{**dict(r), "details": json.loads(r["details"])} for r in rows]
