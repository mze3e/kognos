"""Firm Brain operations intended to run behind Kognita's MCP proxy.

AccessDeniedError, NotFoundError and ProposeLockedError are fail-closed errors.
The caller context must be supplied by a trusted Kognita integration.
"""
from __future__ import annotations

import base64
import json
import math
import re
import sqlite3
import uuid
from collections.abc import Sequence
from dataclasses import asdict
from datetime import datetime, timezone
from typing import Any

from .index import SqliteIndex, check_fts5_available
from .vault import _instant
from .models import CallerContext, CatalogFilter, TruthMapEntry, classification_at_most


class KognosError(Exception): pass
class AccessDeniedError(KognosError, PermissionError): pass
class NotFoundError(KognosError, LookupError): pass
class ProposeLockedError(AccessDeniedError): pass


class FirmBrainService:
    def __init__(self, index: SqliteIndex, *, truth_map: list[TruthMapEntry] | None = None, propose_locked: bool = False):
        self.index = index
        self.truth_map = truth_map
        self.propose_locked = propose_locked

    def _filter(self, caller: CallerContext, **kwargs) -> CatalogFilter:
        if not caller.collections or not caller.zones:
            raise AccessDeniedError("Collections and zones are required")
        return CatalogFilter(collections=caller.collections, zones=caller.zones, max_classification=caller.max_classification, allow_drafts=caller.allow_drafts, **kwargs)

    def whoami(self, caller: CallerContext) -> dict:
        return asdict(caller)

    def get_truth_map(self, caller: CallerContext) -> dict:
        f = self._filter(caller)
        records = self.index.filter_catalog(f, limit=2**31-1)
        if self.truth_map is None:
            entries = [TruthMapEntry(r["ontology_class"], r["owner"], r["collection"], zones=r["zones"]) for r in records if r["ontology_class"] and r["owner"]]
        else:
            entries = [e for e in self.truth_map if e.collection in caller.collections and e.zones and set(e.zones).intersection(caller.zones)]
        unique = {(e.question_class, e.owner, e.collection, e.system, tuple(e.zones)): e for e in entries}
        return {"entries": [asdict(e) for e in unique.values()]}

    def get_context_pack(self, caller: CallerContext, purpose: str, entity: str | None = None, *, query: str | None = None, query_vector: Sequence[float] | None = None, limit: int = 10, as_of_valid: str | None = None, as_of_recorded: str | None = None, rrf_k: float = 60, text_weight: float = 1, vector_weight: float = 1, depth: int = 1, link_types: Sequence[str] | None = None, direction: str = "out") -> dict:
        if limit < 1 or not all(math.isfinite(x) for x in (rrf_k, text_weight, vector_weight)) or rrf_k < 0 or text_weight < 0 or vector_weight < 0:
            raise ValueError("Invalid ranking parameters")
        now = datetime.now(timezone.utc).isoformat()
        f = self._filter(caller, as_of_valid=as_of_valid or now, as_of_recorded=as_of_recorded or now)
        records = {r["note_id"]: r for r in self.index.filter_catalog(f, limit=2**31-1)}
        f._catalog_snapshot = records
        text = query or entity or purpose
        if vector_weight and hasattr(self.index, "validate_embedding_provider"):
            self.index.validate_embedding_provider()
        pool = max(50, 5 * limit)
        hits = self.index.search_text(text, limit=pool, filters=f) if text_weight else []
        provider = self.index.embedding_provider
        if query_vector is None and provider and vector_weight and (getattr(provider, "is_local", False) is True or self.index.remote_max_classification is not None):
            query_vector = provider.embed_query(text)
        vector_hits = self.index.search_vector(query_vector, limit=pool, filters=f) if query_vector is not None and vector_weight else []
        fused = {}
        for name, ranked, weight in (("text", hits, text_weight), ("vector", vector_hits, vector_weight)):
            for rank, hit in enumerate(ranked, 1):
                entry = fused.setdefault((hit.note_id, hit.anchor), {"hit": hit, "score": 0.0, "breakdown": {}})
                contribution = weight / (rrf_k + rank)
                entry["score"] += contribution
                entry["breakdown"][name] = {"rank": rank, "raw_score": hit.score, "normalized_score": (1 / (rrf_k + rank)), "weight": weight, "contribution": contribution}
        passages, citations = [], []
        for entry in sorted(fused.values(), key=lambda item: (-item["score"], item["hit"].note_id, item["hit"].anchor))[:limit]:
            hit = entry["hit"]
            passage = asdict(hit)
            passage["score"] = entry["score"]
            passage["score_type"] = "rrf"
            passage["score_breakdown"] = entry["breakdown"]
            passages.append(passage)
            record = records.get(hit.note_id)
            if record is None:
                passages.pop()
                continue
            citation = {key: record[key] for key in ("note_id", "path", "title", "content_hash", "source_ref", "approval_status", "valid_from", "valid_to", "recorded_at", "recorded_until")}
            citation.update(anchor=hit.anchor, section=hit.anchor, classification=hit.classification, snippet=hit.body, score=passage["score"], score_type="rrf", score_breakdown=entry["breakdown"])
            citations.append(citation)
        result: dict[str, Any] = {"purpose": purpose, "passages": passages, "citations": citations}
        if entity:
            record = records.get(entity)
            if record:
                visible = {k: record[k] for k in ("note_id", "title", "ontology_class", "collection", "classification", "owner", "content_hash")}
                neighbours = [asdict(n) for n in self.index.neighbours(entity, depth=depth, link_types=link_types, direction=direction, filters=f) if n.note_id in records]
                result["entity"] = {**visible, "neighbours": neighbours}
                result["graph_paths"] = neighbours
        return result

    def get_playbook(self, caller: CallerContext, key: str) -> dict:
        f = self._filter(caller, approval_statuses=["approved"])
        records = self.index.filter_catalog(f, limit=2**31-1)
        for r in records:
            if r["playbook_key"] == key or (r["collection"] == "playbooks" and r["note_id"].split("/")[-1] == key):
                sections = self._sections(r["note_id"], caller)
                return {"key": key, "title": r["title"], "body": self._render(sections), "version": r["version"], "published_at": r["published_at"]}
        raise NotFoundError("Playbook unavailable")

    def resolve_source(self, caller: CallerContext, question_class: str) -> dict:
        try:
            entries = self.get_truth_map(caller)["entries"]
        except AccessDeniedError:
            return {"answerable": False, "owner": ""}
        matches = [e for e in entries if e["question_class"] == question_class and e["owner"]]
        return {"answerable": True, "owner": matches[0]["owner"]} if matches else {"answerable": False, "owner": ""}

    def _sections(self, note_id: str, caller: CallerContext) -> list[dict]:
        return [dict(r) for r in self.index.conn.execute("SELECT * FROM sections WHERE note_id=? ORDER BY rowid", (note_id,)) if classification_at_most(r["classification"], caller.max_classification)]

    @staticmethod
    def _render(sections: list[dict]) -> str:
        return "\n\n".join((("#" * s["level"] + " " + s["heading"] + "\n") if s["level"] else "") + s["body"] for s in sections)

    def get_passage(self, caller: CallerContext, ref: str, mode: str = "read", *, query: str | None = None, as_of_valid: str | None = None, as_of_recorded: str | None = None) -> dict:
        if mode not in ("read", "grep"): raise AccessDeniedError("Invalid passage mode")
        f = self._filter(caller, as_of_valid=as_of_valid, as_of_recorded=as_of_recorded)
        records = self.index.filter_catalog(f, limit=2**31-1)
        note_ref, _, anchor = ref.partition("#")
        if mode == "read":
            r = next((r for r in records if r["note_id"] == note_ref), None)
            if not r: raise NotFoundError("Passage unavailable")
            sections = self._sections(r["note_id"], caller)
            if anchor:
                sections = [s for s in sections if s["anchor"] == anchor]
                if not sections: raise NotFoundError("Passage unavailable")
            return {"note_id": r["note_id"], "path": r["path"], "content_hash": r["content_hash"], "sections": sections, "body": self._render(sections)}
        if not query: raise ValueError("A grep query is required")
        if len(query) > 256 or re.search(r"\([^)]*[+*][^)]*\)[+*{]", query):
            raise ValueError("Unsafe grep expression")
        try:
            pattern = re.compile(query)
        except re.error as exc:
            raise ValueError("Invalid grep expression") from exc
        selected = [r for r in records if note_ref == "*" or r["note_id"] == note_ref or r["note_id"].startswith(note_ref.rstrip("/") + "/") or r["collection"] == note_ref]
        if not selected and note_ref != "*": raise NotFoundError("Passage unavailable")
        matches = []
        for r in selected:
            for s in self._sections(r["note_id"], caller):
                if anchor and s["anchor"] != anchor: continue
                for number, line in enumerate(s["body"].splitlines(), 1):
                    if pattern.search(line): matches.append({"note_id": r["note_id"], "path": r["path"], "anchor": s["anchor"], "classification": s["classification"], "line": number, "text": line, "content_hash": r["content_hash"]})
        return {"matches": matches}

    def list_signals_since(self, caller: CallerContext, cursor: str | None = None, *, limit: int = 50) -> dict:
        if limit < 1: raise ValueError("Limit must be positive")
        f = self._filter(caller)
        # Signals include ended records, so catalog scope is checked at each event time.
        records = []
        for row in self.index.conn.execute("SELECT * FROM notes"):
            r = dict(row)
            zones = [x[0] for x in self.index.conn.execute("SELECT zone FROM note_zones WHERE note_id=?", (r["note_id"],))]
            if r["collection"] not in f.collections or not set(zones).intersection(f.zones): continue
            if not classification_at_most(r["classification"], f.max_classification): continue
            if r["approval_status"] not in (["approved", "draft", "in_review"] if f.allow_drafts else ["approved"]): continue
            now = datetime.now(timezone.utc)
            if r["recorded_at"] and _instant(r["recorded_at"]) > now: continue
            for field, kind in (("recorded_at", "new"), ("valid_to", "ended"), ("recorded_until", "ended")):
                if r[field] and _instant(r[field]) <= now: records.append({"note_id": r["note_id"], "kind": kind, "timestamp": r[field], "field": field})
            if r["supersedes"] and r["recorded_at"]: records.append({"note_id": r["note_id"], "kind": "superseded", "timestamp": r["recorded_at"], "field": "supersedes"})
        records.sort(key=lambda x: (x["timestamp"], x["note_id"], x["field"]))
        if cursor:
            try:
                position = tuple(json.loads(base64.urlsafe_b64decode(cursor.encode()).decode()))
                if len(position) != 3: raise ValueError
            except Exception as exc: raise ValueError("Invalid cursor") from exc
            records = [r for r in records if (r["timestamp"], r["note_id"], r["field"]) > position]
        page = records[:limit]
        next_cursor = cursor or ""
        if page:
            last = page[-1]
            next_cursor = base64.urlsafe_b64encode(json.dumps([last["timestamp"], last["note_id"], last["field"]]).encode()).decode()
        return {"signals": page, "cursor": next_cursor}

    def propose(self, caller: CallerContext, kind: str, payload: dict) -> dict:
        if caller.propose_locked or self.propose_locked: raise ProposeLockedError("Proposals are locked")
        self._filter(caller)
        if kind not in ("working", "relationship", "institutional", "verified_fact") or not isinstance(payload, dict) or not payload:
            raise ValueError("Invalid proposal")
        proposal_id = str(uuid.uuid4())
        with self.index.conn:
            self.index.conn.execute("INSERT INTO proposals VALUES (?,?,?,?,?)", (proposal_id, caller.caller_id, kind, json.dumps(payload), datetime.now(timezone.utc).isoformat()))
        return {"proposalId": proposal_id}

    def health(self, caller: CallerContext | None = None) -> dict:
        fts = check_fts5_available()
        conn = self.index.conn
        metadata = dict(conn.execute("SELECT key,value FROM metadata"))
        try:
            self.index.validate_embedding_provider()
            vector_ok = True
        except ValueError:
            vector_ok = False
        summary = json.loads(metadata["last_sync_summary"]) if metadata.get("last_sync_summary") else None
        return {"status": "ok" if fts and vector_ok and not (summary and summary.get("failed")) else "degraded", "fts5_available": fts, "sqlite_version": sqlite3.sqlite_version, "note_count": conn.execute("SELECT count(*) FROM notes").fetchone()[0], "section_count": conn.execute("SELECT count(*) FROM sections").fetchone()[0], "edge_count": conn.execute("SELECT count(*) FROM edges").fetchone()[0], "last_indexed_at": metadata.get("last_indexed_at"), "backend": "sqlite",  "vector_count": conn.execute("SELECT count(*) FROM vectors").fetchone()[0], "last_sync_summary": {k: (len(v) if isinstance(v, list) else v) for k, v in summary.items()} if summary else None}


KognosService = FirmBrainService


def _schema(properties: dict, required: list[str] | None = None) -> dict:
    return {"type": "object", "properties": properties, "required": required or [], "additionalProperties": False}


_string = {"type": "string"}
_nullable = {"type": ["string", "null"]}
MCP_TOOLS = [
    {"name": "whoami", "inputSchema": _schema({})},
    {"name": "get_truth_map", "inputSchema": _schema({})},
    {"name": "get_context_pack", "inputSchema": _schema({"purpose": _string, "entity": _nullable, "query": _nullable, "query_vector": {"type": ["array", "null"], "items": {"type": "number"}}, "limit": {"type": "integer", "minimum": 1}, "as_of_valid": _nullable, "as_of_recorded": _nullable, "rrf_k": {"type": "number", "minimum": 0}, "text_weight": {"type": "number", "minimum": 0}, "vector_weight": {"type": "number", "minimum": 0}}, ["purpose"])},
    {"name": "get_playbook", "inputSchema": _schema({"key": _string}, ["key"])},
    {"name": "resolve_source", "inputSchema": _schema({"question_class": _string}, ["question_class"])},
    {"name": "get_passage", "inputSchema": _schema({"ref": _string, "mode": {"type": "string", "enum": ["read", "grep"]}, "query": _nullable, "as_of_valid": _nullable, "as_of_recorded": _nullable}, ["ref"])},
    {"name": "list_signals_since", "inputSchema": _schema({"cursor": _nullable, "limit": {"type": "integer", "minimum": 1}}, [])},
    {"name": "propose", "inputSchema": _schema({"kind": {"type": "string", "enum": ["working", "relationship", "institutional", "verified_fact"]}, "payload": {"type": "object"}}, ["kind", "payload"])},
    {"name": "health", "inputSchema": _schema({})},
]


_DESCRIPTIONS = {
    "whoami": "Return the caller identity and entitlements.",
    "get_truth_map": "List authoritative sources visible to the caller.",
    "get_context_pack": "Retrieve scoped passages and optional entity context.",
    "get_playbook": "Retrieve an approved playbook within the caller scope.",
    "resolve_source": "Resolve a question class to an authorized owner.",
    "get_passage": "Read or search authorized note sections.",
    "list_signals_since": "List scoped changes after a cursor.",
    "propose": "Submit a gated proposal without changing the vault.",
    "health": "Report index and storage health.",
}
for _tool in MCP_TOOLS:
    _tool["description"] = _DESCRIPTIONS[_tool["name"]]


def dispatch_mcp_tool(service: FirmBrainService, caller: CallerContext, tool_name: str, arguments: dict) -> dict:
    if tool_name not in {tool["name"] for tool in MCP_TOOLS}: raise NotFoundError("Unknown tool")
    if not isinstance(arguments, dict): raise ValueError("Arguments must be an object")
    return getattr(service, tool_name)(caller, **arguments)
