"""Firm Brain operations intended to run behind Kognita's MCP proxy.

AccessDeniedError, NotFoundError and ProposeLockedError are fail-closed errors.
The caller context must be supplied by a trusted Kognita integration.
"""
from __future__ import annotations

import base64
import json
import math
import re
import uuid
from collections.abc import Sequence
from dataclasses import asdict
from datetime import datetime, timezone
from typing import Any

from .index import IndexBackend
from .vault import _instant
from .models import CallerContext, CatalogFilter, TruthMapEntry, classification_at_most
from .writeback import decide, validate_tier, end_times


class KognosError(Exception): pass
class AccessDeniedError(KognosError, PermissionError): pass
class NotFoundError(KognosError, LookupError): pass
class ProposeLockedError(AccessDeniedError): pass


class FirmBrainService:
    def __init__(self, index: IndexBackend, *, truth_map: list[TruthMapEntry] | None = None, propose_locked: bool = False, gate=None):
        self.gate = gate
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
            citation = {key: record.get(key) for key in ("note_id", "path", "title", "content_hash", "source_ref", "approval_status", "valid_from", "valid_to", "recorded_at", "recorded_until")}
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

    def _vault_playbook(self, caller: CallerContext, key: str) -> dict:
        f = self._filter(caller, approval_statuses=["approved"])
        records = self.index.filter_catalog(f, limit=2**31-1)
        for r in records:
            if r["playbook_key"] == key or (r["collection"] == "playbooks" and r["note_id"].split("/")[-1] == key):
                sections = self._sections(r["note_id"], caller)
                return {"key": key, "title": r["title"], "body": self._render(sections), "version": r["version"], "published_at": r["published_at"], "citation": {k: r.get(k) for k in ("note_id", "path", "content_hash", "source_ref")}}
        raise NotFoundError("Playbook unavailable")

    def resolve_source(self, caller: CallerContext, question_class: str) -> dict:
        try:
            entries = self.get_truth_map(caller)["entries"]
        except AccessDeniedError:
            return {"answerable": False, "owner": ""}
        matches = [e for e in entries if e["question_class"] == question_class and e["owner"]]
        return {"answerable": True, "owner": matches[0]["owner"]} if matches else {"answerable": False, "owner": ""}

    def _sections(self, note_id: str, caller: CallerContext) -> list[dict]:
        return [r for r in self.index.get_sections(note_id) if classification_at_most(r["classification"], caller.max_classification)]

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
        if len(query) > 256 or re.search(r"[+*{?]", query):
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

    def _legacy_signals_since(self, caller: CallerContext, cursor: str | None = None, *, limit: int = 50) -> dict:
        if limit < 1: raise ValueError("Limit must be positive")
        f = self._filter(caller)
        # Signals include ended records, so catalog scope is checked at each event time.
        records = []
        for r in self.index.list_signal_notes():
            zones = r["zones"]
            if r["collection"] not in f.collections or not set(zones).intersection(f.zones): continue
            if not classification_at_most(r["classification"], f.max_classification): continue
            if r["approval_status"] not in (["approved", "draft"] if f.allow_drafts else ["approved"]): continue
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

    def emit_signal(self, caller, event_type, payload, collection, zones, classification="internal", approval_status="approved", occurred_at=None):
        return self.index.emit_signal(caller, event_type, payload, collection, zones, classification, approval_status, occurred_at)

    @staticmethod
    def _signal_visible(caller, signal, as_of):
        try:
            return (signal.get("collection") in caller.collections
                    and bool(set(signal.get("zones") or []).intersection(caller.zones))
                    and classification_at_most(signal.get("classification"), caller.max_classification)
                    and (signal.get("approval_status") == "approved" or
                         caller.allow_drafts and signal.get("approval_status") == "draft")
                    and _instant(signal.get("occurred_at") or signal.get("created_at")) <= as_of)
        except (ValueError, TypeError, KeyError, AttributeError):
            return False

    def list_signals_since(self, caller, cursor=None, *, limit=50, as_of=None):
        self._filter(caller)
        if not isinstance(limit, int) or isinstance(limit, bool) or limit < 1:
            raise ValueError("Limit must be positive")
        # Legacy note cursors remain readable for existing integrations.
        if isinstance(cursor, str) and cursor and not cursor.isdigit() and not cursor.startswith("signal:"):
            return self._legacy_signals_since(caller, cursor, limit=limit)
        if cursor is None or cursor == "":
            after = 0
        elif isinstance(cursor, int) and not isinstance(cursor, bool) and cursor >= 0:
            after = cursor
        elif isinstance(cursor, str) and re.fullmatch(r"(?:signal:)?[0-9]+", cursor):
            after = int(cursor.removeprefix("signal:"))
        else:
            raise ValueError("Invalid cursor")
        instant = _instant(as_of) if as_of else datetime.now(timezone.utc)
        # Legacy vault signals predate durable signal storage.
        if cursor is None and as_of is None and not self.index.list_signals(0, 1):
            legacy = self._legacy_signals_since(caller, limit=limit)
            if legacy["signals"]:
                return {**legacy, "next_cursor": legacy["cursor"], "has_more": len(legacy["signals"]) == limit}
        visible = []
        scan = after
        while True:
            batch = self.index.list_signals(scan, 256)
            if not batch:
                break
            for signal in batch:
                scan = signal["id"]
                if self._signal_visible(caller, signal, instant):
                    visible.append(signal)
                    if len(visible) > limit:
                        break
            if len(visible) > limit or len(batch) < 256:
                break
        page = visible[:limit]
        next_cursor = str(page[-1]["id"] if page else after)
        return {"signals": page, "next_cursor": next_cursor, "cursor": next_cursor, "has_more": len(visible) > limit}

    def _playbooks(self):
        records, after = {}, 0
        while True:
            batch = self.index.list_signals(after, 256)
            if not batch:
                return records
            for signal in batch:
                after = signal["id"]
                if signal.get("event_type") == "playbook_workflow":
                    item = signal.get("payload")
                    if isinstance(item, dict) and "key" in item and "version" in item:
                        records[(item["key"], item["version"])] = item
            if len(batch) < 256:
                return records

    def _playbook_allowed(self, caller, item):
        signal = {**item, "approval_status": "approved", "occurred_at": item.get("recorded_at")}
        if not self._signal_visible(caller, signal, datetime.now(timezone.utc)):
            return False
        now = datetime.now(timezone.utc)
        try:
            return all(not item.get(field) or (test(_instant(item[field]), now)) for field, test in (
                ("valid_from", lambda a, b: a <= b), ("valid_to", lambda a, b: a > b),
                ("recorded_until", lambda a, b: a > b)))
        except (ValueError, TypeError):
            return False

    def _save_playbook(self, caller, item):
        self.emit_signal(caller, "playbook_workflow", item, item["collection"], item["zones"], item["classification"],
                         "draft" if item["status"] in ("draft", "review") else "approved")
        return dict(item)

    def _playbook_gate(self, caller, action, item):
        decision = decide(self.gate, action=action, caller=caller, resource=item["key"], tier="institutional", payload=item)
        if decision["outcome"] != "ALLOW":
            raise PermissionError("Kognita gate must allow playbook action")
        return decision

    def create_playbook_draft(self, caller, key, title, body, version, collection, zones, classification="internal", **kwargs):
        self._filter(caller)
        if not all(isinstance(x, str) and x for x in (key, title, body, version)):
            raise ValueError("Playbook fields are required")
        item = dict(key=key, title=title, body=body, version=version, collection=collection, zones=list(zones),
                    classification=classification, status="draft", author=caller.caller_id,
                    recorded_at=datetime.now(timezone.utc).isoformat(), published_at=None,
                    **{k: v for k, v in kwargs.items() if k in ("valid_from", "valid_to", "recorded_until", "source_ref")})
        if not self._playbook_allowed(caller, item):
            raise AccessDeniedError("Playbook scope unavailable")
        if (key, version) in self._playbooks():
            raise ValueError("Playbook version already exists")
        self._playbook_gate(caller, "create_playbook_draft", item)
        return self._save_playbook(caller, item)

    def _transition_playbook(self, caller, key, version, expected, target, *, approver=None, reason=""):
        self._filter(caller)
        item = self._playbooks().get((key, version))
        if not item or not self._playbook_allowed(caller, item):
            raise NotFoundError("Playbook unavailable")
        if item["status"] != expected:
            raise ValueError("Invalid playbook transition")
        item = dict(item)
        if target == "published":
            if caller.caller_id == item["author"] or (approver is not None and approver == item["author"]):
                raise PermissionError("Independent approver required")
            decision = self._playbook_gate(caller, "publish_playbook", item)
            item.update(published_at=datetime.now(timezone.utc).isoformat(), approver=approver or caller.caller_id,
                        decision_id=decision["decision_id"], evidence_id=decision["evidence_id"])
        elif target == "deprecated":
            decision = self._playbook_gate(caller, "deprecate_playbook", item)
            item.update(deprecation_reason=reason, deprecation_decision_id=decision["decision_id"], deprecation_evidence_id=decision["evidence_id"])
        item["status"] = target
        return self._save_playbook(caller, item)

    def submit_playbook_for_review(self, caller, key, version):
        return self._transition_playbook(caller, key, version, "draft", "review")

    def publish_playbook(self, caller, key, version, approver=None):
        return self._transition_playbook(caller, key, version, "review", "published", approver=approver)

    def deprecate_playbook(self, caller, key, version, reason=""):
        return self._transition_playbook(caller, key, version, "published", "deprecated", reason=reason)

    def get_playbook(self, caller, key, version=None, include_draft=False, include_deprecated=False):
        self._filter(caller)
        items = [item for (k, v), item in self._playbooks().items() if k == key and (version is None or v == version)
                 and self._playbook_allowed(caller, item) and (item["status"] == "published" or
                 item["status"] == "draft" and include_draft and caller.allow_drafts or
                 item["status"] == "deprecated" and include_deprecated)]
        try:
            vault = self._vault_playbook(caller, key)
            if version is None or vault["version"] == version:
                items.append({**vault, "status": "published"})
        except NotFoundError:
            pass
        if not items:
            raise NotFoundError("Playbook unavailable")
        def sort_key(item):
            return (item.get("published_at") or item.get("recorded_at") or "", str(item.get("version") or ""))
        return max(items, key=sort_key)

    def propose(self, caller: CallerContext, kind: str, payload: dict) -> dict:
        if caller.propose_locked or self.propose_locked: raise ProposeLockedError("Proposals are locked")
        self._filter(caller)
        if kind not in ("working", "relationship", "institutional", "verified_fact") or not isinstance(payload, dict) or not payload:
            raise ValueError("Invalid proposal")
        validate_tier(kind, payload, caller.caller_id)
        decision = decide(self.gate, action="propose", caller=caller, resource=kind, tier=kind, payload=payload)
        proposal_id = str(uuid.uuid4())
        self.index.record_proposal(proposal_id, kind, {**payload, "_kognita_decision": decision}, caller.caller_id)
        return {"proposalId": proposal_id, **decision}

    def apply_writeback(self, caller: CallerContext, tier: str, note) -> dict:
        """Apply a new note to the index after a fresh gate decision."""
        self._filter(caller)
        payload = {"note_id": note.note_id, "source_ref": note.front_matter.source_ref,
                   **note.front_matter.extra}
        validate_tier(tier, payload, caller.caller_id)
        fm = note.front_matter
        if (fm.collection not in caller.collections or not set(fm.zones).intersection(caller.zones)
                or not classification_at_most(fm.classification, caller.max_classification)):
            raise AccessDeniedError("Note outside caller scope")
        decision = decide(self.gate, action="apply", caller=caller, resource=note.note_id, tier=tier, payload=payload)
        if self.index.get_note(note.note_id) is not None:
            raise ValueError("Existing notes cannot be overwritten")
        audit_id = str(uuid.uuid4())
        self.index.record_proposal(audit_id, tier, {**payload, "_kognita_decision": decision}, caller.caller_id)
        self.index.index_note(note)
        return {"proposalId": audit_id, **decision}

    def append_end_record(self, caller, vault_root, note_id, valid_to=None, recorded_until=None, reason="", supersedes_payload=None):
        """Close a note by appending an auditable vault event."""
        from pathlib import Path
        from .vault import load_note, write_end_record, read_end_records

        self._filter(caller)
        payload = {"note_id": note_id, "valid_to": valid_to, "recorded_until": recorded_until,
                   "reason": reason, "supersedes_payload": supersedes_payload}
        decision = decide(self.gate, action="append_end_record", caller=caller, resource=note_id, tier="institutional", payload=payload)
        if not hasattr(self.index, "record_end_record") or not hasattr(self.index, "get_end_record"):
            raise NotImplementedError("Index backend does not support end records")
        root = Path(vault_root).resolve()
        if not root.is_dir():
            raise ValueError("Vault root must be an existing directory")
        note = self.index.get_note(note_id)
        if not note or note["collection"] not in caller.collections or not set(note["zones"]).intersection(caller.zones) or not classification_at_most(note["classification"], caller.max_classification):
            raise NotFoundError("Note unavailable")
        source = (root / note["path"]).resolve()
        if not source.is_relative_to(root) or not source.is_file() or load_note(source, root).content_hash != note["content_hash"]:
            raise ValueError("Indexed note does not match vault")
        if self.index.get_end_record(note_id) or any(e["note_id"] == note_id for e in read_end_records(root)):
            raise ValueError("Note is already closed")
        valid_to, recorded_until = end_times(note, valid_to, recorded_until)
        replacement_path = None
        replacement = None
        replacement_created = False
        event = {"note_id": note_id, "valid_to": valid_to, "recorded_until": recorded_until, "reason": reason, **decision}
        try:
            if supersedes_payload is not None:
                if not isinstance(supersedes_payload, dict):
                    raise ValueError("Superseding payload must be an object")
                new_id = supersedes_payload.get("note_id")
                if not isinstance(new_id, str) or not new_id or new_id.startswith(".") or any(part in ("", ".", "..") or part.startswith(".") for part in new_id.split("/")):
                    raise ValueError("Invalid replacement note ID")
                replacement_path = (root / (new_id + ".md")).resolve()
                if not replacement_path.is_relative_to(root) or not replacement_path.parent.is_dir() or self.index.get_note(new_id):
                    raise ValueError("Invalid or existing replacement")
                fields = {key: note[key] for key in ("title", "ontology_class", "collection", "classification", "owner", "source_ref", "approval_status") if note.get(key) is not None}
                fields.update(zones=note["zones"], valid_from=valid_to, recorded_at=recorded_until, supersedes=note_id)
                fields.update({k: v for k, v in supersedes_payload.items() if k not in ("note_id", "body", "supersedes", "valid_from", "recorded_at", "valid_to", "recorded_until")})
                if fields["collection"] not in caller.collections or not set(fields["zones"]).intersection(caller.zones) or not classification_at_most(fields["classification"], caller.max_classification):
                    raise AccessDeniedError("Replacement outside caller scope")
                text = "---\n" + "".join(f"{k}: {json.dumps(v)}\n" for k, v in fields.items()) + "---\n" + str(supersedes_payload.get("body", "")) + "\n"
                with replacement_path.open("x", encoding="utf-8") as stream:
                    replacement_created = True
                    stream.write(text)
                replacement = load_note(replacement_path, root)
                event["superseding_note_id"] = new_id
            ledger_path = write_end_record(root, event)
            try:
                self.index.record_end_record(event, replacement)
            except Exception:
                ledger_path.unlink()
                raise
        except Exception:
            if replacement_created:
                replacement_path.unlink()
            raise
        return event

    apply_proposal = apply_writeback

    def health(self, caller: CallerContext | None = None) -> dict:
        return self.index.stats()


KognosService = FirmBrainService


def _schema(properties: dict, required: list[str] | None = None) -> dict:
    return {"type": "object", "properties": properties, "required": required or [], "additionalProperties": False}


_string = {"type": "string"}
_nullable = {"type": ["string", "null"]}
MCP_TOOLS = [
    {"name": "whoami", "inputSchema": _schema({})},
    {"name": "get_truth_map", "inputSchema": _schema({})},
    {"name": "get_context_pack", "inputSchema": _schema({"purpose": _string, "entity": _nullable, "query": _nullable, "query_vector": {"type": ["array", "null"], "items": {"type": "number"}}, "limit": {"type": "integer", "minimum": 1}, "as_of_valid": _nullable, "as_of_recorded": _nullable, "rrf_k": {"type": "number", "minimum": 0}, "text_weight": {"type": "number", "minimum": 0}, "vector_weight": {"type": "number", "minimum": 0}, "depth": {"type": "integer", "minimum": 1, "maximum": 5}, "link_types": {"oneOf": [{"type": "string"}, {"type": "array", "items": {"type": "string"}}]}, "direction": {"type": "string", "enum": ["out", "in", "both"]}}, ["purpose"])},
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
