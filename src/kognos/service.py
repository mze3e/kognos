"""Firm Brain operations intended to run behind Kognita's MCP proxy.

AccessDeniedError, NotFoundError and ProposeLockedError are fail-closed errors.
The caller context must be supplied by a trusted Kognita integration.
"""
from __future__ import annotations

import base64
from bisect import bisect_right
from contextlib import nullcontext
import hashlib
from pathlib import Path
from functools import lru_cache
import json
import math
import re
import sqlite3
import time
import uuid
from collections.abc import Sequence
from dataclasses import asdict
from datetime import datetime, timezone
from typing import Any

from .index import IndexBackend
from .vault import _instant, parse_front_matter
from .models import CallerContext, CatalogFilter, TruthMapEntry, classification_at_most
from .writeback import decide, validate_tier, end_times


_MAX_BITMAP_BYTES = 1 << 20  # 1 MiB decoded, far above any legitimate deferred window.


def _pack_ranges(values):
    result = []
    for value in sorted(set(values)):
        if result and value == result[-1][1] + 1:
            result[-1][1] = value
        else:
            result.append([value, value])
    return result


def _pack_bitmap(values, lo):
    hi = max(values)
    bitmap = bytearray((hi - lo + 7) // 8)
    for value in values:
        idx = value - lo - 1
        bitmap[idx // 8] |= 1 << (idx % 8)
    return {"lo": lo, "bits": base64.urlsafe_b64encode(bytes(bitmap)).decode()}


def _ranges(values):
    """Encode a (possibly scattered) id set as whichever of range-pairs or a
    bitmap serializes smaller, so a cursor stays bounded even when deferred
    ids do not form long contiguous runs (e.g. alternating due/not-due)."""
    values = set(values)
    if not values:
        return []
    pairs = _pack_ranges(values)
    # Check the span first: a small cursor can name ids that are billions apart.
    if len(pairs) <= 32 or max(values) - min(values) >= 8 * _MAX_BITMAP_BYTES:
        return pairs
    bitmap = _pack_bitmap(values, min(values) - 1)
    if len(json.dumps(bitmap, separators=(",", ":"))) < len(json.dumps(pairs, separators=(",", ":"))):
        return bitmap
    return pairs


def _validate_ranges(ranges, after):
    if isinstance(ranges, dict):
        if (set(ranges) != {"lo", "bits"} or not isinstance(ranges["lo"], int) or isinstance(ranges["lo"], bool)
                or ranges["lo"] < 0 or ranges["lo"] > after or not isinstance(ranges["bits"], str)):
            raise ValueError("Invalid cursor")
        try:
            raw = base64.b64decode(ranges["bits"].encode(), altchars=b"-_", validate=True)
        except Exception as exc:
            raise ValueError("Invalid cursor") from exc
        if len(raw) > _MAX_BITMAP_BYTES:
            raise ValueError("Invalid cursor")
        return ranges
    if not isinstance(ranges, list):
        raise ValueError("Invalid cursor")
    previous = 0
    for pair in ranges:
        if (not isinstance(pair, list) or len(pair) != 2 or
                any(not isinstance(n, int) or isinstance(n, bool) for n in pair) or
                pair[0] <= previous or pair[1] < pair[0] or pair[1] > after):
            raise ValueError("Invalid cursor")
        previous = pair[1]
    return ranges


@lru_cache(maxsize=64)
def _decode_bits(bits):
    return base64.urlsafe_b64decode(bits.encode())


def _feed_signal(signal):
    # The feed announces a playbook; get_playbook serves its text under the current vault scope.
    if signal.get("event_type") == "playbook_workflow" and isinstance(signal.get("payload"), dict):
        return {**signal, "payload": {k: v for k, v in signal["payload"].items() if k != "body"}}
    return signal


def _copy_ranges(ranges):
    return dict(ranges) if isinstance(ranges, dict) else [pair[:] for pair in ranges]


def _in_ranges(value, ranges):
    if isinstance(ranges, dict):
        idx = value - ranges["lo"] - 1
        if idx < 0:
            return False
        byte_index, bit_index = divmod(idx, 8)
        raw = _decode_bits(ranges["bits"])
        if byte_index >= len(raw):
            return False
        return bool(raw[byte_index] & (1 << bit_index))
    position = bisect_right(ranges, [value, float("inf")]) - 1
    return position >= 0 and value <= ranges[position][1]


class KognosError(Exception): pass
class AccessDeniedError(KognosError, PermissionError): pass
class NotFoundError(KognosError, LookupError): pass
class ProposeLockedError(AccessDeniedError): pass


MAX_SEARCH_TEXT = 4096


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

    def check_access(self) -> None:
        """A vault is open to direct connections or connected to Kognita, never both."""
        from .writeback import OpenGate, is_open
        find_root = getattr(self.index, "get_vault_root", None)
        root = find_root() if find_root else None
        if bool(root and is_open(root)) != isinstance(self.gate, OpenGate):
            raise AccessDeniedError("This vault is not set up for this kind of connection")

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
        if not isinstance(purpose, str) or any(value is not None and not isinstance(value, str) for value in (entity, query)):
            raise ValueError("Search text must be a string")
        if any(len(value) > MAX_SEARCH_TEXT for value in (purpose, entity, query) if value is not None):
            raise ValueError("Search text is too long")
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

    def _vault_playbook(self, caller: CallerContext, key: str, version: str | None = None) -> dict:
        f = self._filter(caller, approval_statuses=["approved"])
        records = self.index.filter_catalog(f, limit=2**31-1)
        matches = [r for r in records if r.get("playbook_key") == key and (version is None or str(r["version"] or "") == str(version)) and (not r.get("published_at") or _instant(r["published_at"]) <= datetime.now(timezone.utc))]
        if not matches:
            raise NotFoundError("Playbook unavailable")
        r = max(matches, key=lambda r: (_instant(r["published_at"] or "0001-01-01"), str(r["version"] or "")))
        sections = self._sections(r["note_id"], caller)
        from .vault import parse_front_matter
        extra = parse_front_matter(r.get("raw_text") or "")[0]
        return {"key": key, "title": r["title"], "body": self._render(sections), "version": r["version"], "published_at": r["published_at"], "approver": extra.get("approver"), "valid_to": r.get("valid_to"), "citation": {k: r.get(k) for k in ("note_id", "path", "content_hash", "source_ref")}}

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
        if not isinstance(query, str) or not query: raise ValueError("A grep query is required")
        if len(query) > 256 or re.search(r"[+*{?(]", query):
            raise ValueError("Unsafe grep expression")
        try:
            pattern = re.compile(query)
        except re.error as exc:
            raise ValueError("Invalid grep expression") from exc
        selected = [r for r in records if note_ref == "*" or r["note_id"] == note_ref or r["note_id"].startswith(note_ref.rstrip("/") + "/") or r["collection"] == note_ref]
        if not selected and note_ref != "*": raise NotFoundError("Passage unavailable")
        matches: list[dict] = []
        most = getattr(self.index, "max_results", None)
        for r in selected:
            for s in self._sections(r["note_id"], caller):
                if anchor and s["anchor"] != anchor: continue
                for number, line in enumerate(s["body"].splitlines(), 1):
                    if not pattern.search(line): continue
                    if most is not None and len(matches) >= most: return {"matches": matches, "more": True}
                    matches.append({"note_id": r["note_id"], "path": r["path"], "anchor": s["anchor"], "classification": s["classification"], "line": number, "text": line, "content_hash": r["content_hash"]})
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
        self.check_access()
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
        now = datetime.now(timezone.utc)
        instant = min(_instant(as_of), now) if as_of else now
        durable_only = isinstance(cursor, int) and not isinstance(cursor, bool) or isinstance(cursor, str) and (cursor.isdigit() or cursor.startswith(("signal:", "v2:")))
        if durable_only:
            return self._durable_signals_since(caller, cursor, limit=limit, instant=instant)
        note_after = 0
        durable_after = 0
        pending = []
        note_pending = []
        note_ranges = []
        pending_ranges = []
        legacy_after = None
        scopes = {}
        note_scopes = {}
        scoped = not cursor
        if isinstance(cursor, str) and cursor.startswith("v7:"):
            try:
                state = json.loads(base64.urlsafe_b64decode(cursor[3:].encode()).decode())
                if not isinstance(state, dict) or set(state) - {"note_after", "durable_after", "pending", "note_pending", "note_ranges", "pending_ranges", "scopes", "note_scopes"}:
                    raise ValueError
                note_after = state.get("note_after") or 0
                durable_after = state.get("durable_after") or 0
                scoped = "scopes" in state
                scopes = state.get("scopes", {})
                note_scopes = state.get("note_scopes", {})
                if not isinstance(note_scopes, dict):
                    raise ValueError
                if not isinstance(scopes, dict):
                    raise ValueError
                for key, value in list(scopes.items()) + list(note_scopes.items()):
                    if not isinstance(key, str) or not isinstance(value, list) or len(value) != 2 or not isinstance(value[0], int) or isinstance(value[0], bool) or value[0] < 0:
                        raise ValueError
                    _validate_ranges(value[1], value[0])
                    parts = json.loads(key)
                    if not isinstance(parts, list) or len(parts) != 4:
                        raise ValueError
                pending = state.get("pending") or []
                note_pending = state.get("note_pending") or []
                note_ranges = _validate_ranges(state.get("note_ranges", []), note_after)
                pending_ranges = _validate_ranges(state.get("pending_ranges", []), durable_after)
                if any(not isinstance(value, int) or isinstance(value, bool) or value < 0 for value in (note_after, durable_after)):
                    raise ValueError
                if not isinstance(pending, list) or any(not isinstance(item, int) or isinstance(item, bool) or item <= 0 for item in pending):
                    raise ValueError
                if not isinstance(note_pending, list) or any(not isinstance(item, int) or isinstance(item, bool) or item <= 0 or item > note_after for item in note_pending):
                    raise ValueError
            except Exception as exc:
                raise ValueError("Invalid cursor") from exc
        elif isinstance(cursor, str) and cursor.startswith(("v3:", "v4:", "v5:", "v6:")):
            raise ValueError("Invalid cursor")
        elif isinstance(cursor, str) and cursor:
            try:
                legacy_after = tuple(json.loads(base64.urlsafe_b64decode(cursor.encode()).decode()))
                if len(legacy_after) != 3 or not all(isinstance(part, str) for part in legacy_after):
                    raise ValueError
                _instant(legacy_after[0])  # Reject cursors whose first part is not a time.
            except Exception as exc:
                raise ValueError("Invalid cursor") from exc
        elif cursor not in (None, ""):
            raise ValueError("Invalid cursor")

        def sort_key(item):
            stamp = item.get("timestamp") or item.get("occurred_at") or item.get("created_at") or ""
            try:
                stamp = _instant(stamp).isoformat()
            except (ValueError, TypeError):
                stamp = str(stamp)
            return (stamp, str(item.get("note_id") or item.get("id") or ""), str(item.get("field") or item.get("event_type") or ""))

        if hasattr(self.index, "list_note_events"):
            stored = self.index.list_note_events(0)
        else:
            stored = getattr(self.index, "_memory_note_events", None)
            if stored is None:
                stored = []
                self.index._memory_note_events = stored
            known = {(event["note_id"], event["field"], event["timestamp"]) for event in stored}
            from .vault import current_note_events
            for event in current_note_events(self.index.list_signal_notes()):
                key = (event["note_id"], event["field"], event["timestamp"])
                if key not in known:
                    stored.append({**event, "seq": len(stored) + 1})
        def event_key(item):
            return (item["note_id"], item["field"], _instant(item["timestamp"]))

        visible_notes = {event_key(item): item for item in self._legacy_signals_since(caller, limit=2**31-1)["signals"]}
        if legacy_after:
            note_after = max((event["seq"] for event in stored), default=0)
            # Earlier versions ordered events by the raw timestamp text, not by instant.
            unread = {key for key, item in visible_notes.items() if (item["timestamp"], item["note_id"], item["field"]) > legacy_after}
            note_pending = [event["seq"] for event in stored if event_key(event) in unread or event_key(event) not in visible_notes]
        legacy = []
        deferred_notes = set(note_pending) | {event["seq"] for event in stored if _in_ranges(event["seq"], note_ranges)}
        scan_notes = note_after
        more_notes = False
        # Cursors created before scoped watermarks keep their original semantics.
        scoped_notes = scoped and (not cursor or "note_scopes" in state)
        note_deferred = {}
        newest = {(event.get("scope"), event_key(event)): event["seq"] for event in stored}
        for event in stored:
            scope = event.get("scope")
            key = scope or json.dumps([None, [], None, None], separators=(",", ":"))
            if scoped_notes and scope:
                collection, zones, classification, approval = json.loads(scope)
                try:
                    allowed = (collection in caller.collections and bool(set(zones).intersection(caller.zones))
                               and classification_at_most(classification, caller.max_classification)
                               and (approval == "approved" or caller.allow_drafts and approval == "draft"))
                except (ValueError, TypeError):
                    allowed = False
                if not allowed:
                    continue
                scope_after, scope_ranges = note_scopes.get(key, [0, []])
                if event["seq"] <= scope_after and not _in_ranges(event["seq"], scope_ranges):
                    continue
                if key not in note_deferred:
                    note_deferred[key] = {e["seq"] for e in stored if _in_ranges(e["seq"], scope_ranges)}
                deferred = note_deferred[key]
            else:
                if event["seq"] <= note_after and event["seq"] not in deferred_notes:
                    continue
                deferred = deferred_notes
            item = visible_notes.get(event_key(event))
            if scope:
                collection, zones, classification, approval = json.loads(scope)
                if not (collection in caller.collections and set(zones).intersection(caller.zones)
                        and classification_at_most(classification, caller.max_classification)
                        and (approval == "approved" or caller.allow_drafts and approval == "draft")):
                    item = None
            if newest[(event.get("scope"), event_key(event))] != event["seq"]:
                deferred.discard(event["seq"])  # Re-approved since; only the newest is news.
            elif item and (not as_of or _instant(item["timestamp"]) <= instant):
                if len(legacy) == limit:
                    more_notes = True
                    break
                legacy.append({**item, "seq": event["seq"]})
                deferred.discard(event["seq"])
            else:
                deferred.add(event["seq"])
            if scoped_notes and scope:
                note_scopes[key] = [max(scope_after, event["seq"]), scope_ranges]
            else:
                scan_notes = max(scan_notes, event["seq"])
        for key, deferred in note_deferred.items():
            if key in note_scopes:
                note_scopes[key] = [note_scopes[key][0], _ranges(deferred)]
        note_take = min(len(legacy), limit)
        page = legacy[:note_take]
        note_after = scan_notes
        durable_cursor = {"scopes": scopes} if scoped else {"after": durable_after, "pending": pending, "ranges": pending_ranges}
        durable = self._durable_signals_since(caller, durable_cursor, limit=max(1, limit - note_take), instant=instant)
        if note_take < limit:
            page.extend(durable["signals"])
        else:
            durable = {"signals": [], "next_cursor": "", "has_more": bool(self._durable_signals_since(caller, durable_cursor, limit=1, instant=instant)["signals"])}
        durable_state = {"after": durable_after, "pending": pending, "ranges": pending_ranges}
        if durable.get("next_cursor", "").startswith("v2:"):
            durable_state = json.loads(base64.urlsafe_b64decode(durable["next_cursor"][3:].encode()).decode())
        state = {"note_after": note_after, "durable_after": durable_state.get("after", durable_after), "pending": durable_state.get("pending") or []}
        if scoped:
            state["scopes"] = durable_state.get("scopes", scopes)
            if scoped_notes:
                state["note_scopes"] = note_scopes
        if durable_state.get("ranges"):
            state["pending_ranges"] = durable_state["ranges"]
        if deferred_notes:
            state["note_ranges"] = _ranges(deferred_notes)
        has_more = more_notes or bool(durable.get("has_more")) or (note_take == limit and bool(durable.get("signals") or durable.get("has_more")))
        next_cursor = "v7:" + base64.urlsafe_b64encode(json.dumps(state, separators=(",", ":")).encode()).decode()
        return {"signals": page, "next_cursor": next_cursor, "cursor": next_cursor, "has_more": has_more}

    def _durable_signals_since(self, caller, cursor, *, limit, instant):
        pending = []
        ranges = []
        if isinstance(cursor, dict) and "scopes" in cursor:
            scopes = {key: [value[0], _copy_ranges(value[1])] for key, value in cursor["scopes"].items()}
            visible = []
            has_more = False
            rows = self.index.list_signals(0, 2**31-1)
            deferred_by_scope = {}
            for signal in rows:
                sid = signal["id"]
                scope = [signal.get("collection"), sorted(signal.get("zones") or []), signal.get("classification"), signal.get("approval_status")]
                key = json.dumps(scope, separators=(",", ":"))
                try:
                    allowed = (scope[0] in caller.collections and bool(set(scope[1]).intersection(caller.zones))
                               and classification_at_most(scope[2], caller.max_classification)
                               and (scope[3] == "approved" or caller.allow_drafts and scope[3] == "draft"))
                except (ValueError, TypeError):
                    allowed = False
                if not allowed:
                    continue
                after, ranges_for_scope = scopes.get(key, [0, []])
                if sid <= after and not _in_ranges(sid, ranges_for_scope):
                    continue
                future = not self._signal_visible(caller, signal, instant)
                if not future and len(visible) == limit:
                    has_more = True
                    break
                if key not in deferred_by_scope:
                    deferred_by_scope[key] = {row["id"] for row in rows if _in_ranges(row["id"], ranges_for_scope)}
                deferred = deferred_by_scope[key]
                if future:
                    deferred.add(sid)
                else:
                    visible.append(_feed_signal(signal))
                    deferred.discard(sid)
                scopes[key] = [max(after, sid), ranges_for_scope]
            for key, deferred in deferred_by_scope.items():
                if key in scopes:
                    scopes[key] = [scopes[key][0], _ranges(deferred)]
            state = {"after": 0, "pending": [], "scopes": scopes}
            next_cursor = "v2:" + base64.urlsafe_b64encode(json.dumps(state, separators=(",", ":")).encode()).decode()
            return {"signals": visible, "next_cursor": next_cursor, "cursor": next_cursor, "has_more": has_more}
        if isinstance(cursor, dict):
            after, pending = cursor.get("after", 0), cursor.get("pending") or []
            ranges = _validate_ranges(cursor.get("ranges", []), after)
        elif isinstance(cursor, str) and cursor.startswith("v2:"):
            try:
                state = json.loads(base64.urlsafe_b64decode(cursor[3:].encode()).decode())
                after, pending = state["after"], state.get("pending", [])
                ranges = _validate_ranges(state.get("ranges", []), after)
                if not isinstance(after, int) or after < 0 or not isinstance(pending, list) or any(not isinstance(i, int) or i <= 0 or i > after for i in pending):
                    raise ValueError
            except Exception as exc:
                raise ValueError("Invalid cursor") from exc
        elif cursor is None or cursor == "":
            after = 0
        elif isinstance(cursor, int) and not isinstance(cursor, bool) and cursor >= 0:
            after = cursor
        elif isinstance(cursor, str) and re.fullmatch(r"(?:signal:)?[0-9]+", cursor):
            after = int(cursor.removeprefix("signal:"))
        else:
            raise ValueError("Invalid cursor")
        rows = self.index.list_signals(0, 2**31-1)
        listed = set(pending)
        candidates = [x for x in rows if x["id"] > after or x["id"] in listed or _in_ranges(x["id"], ranges)]
        visible = []
        deferred = set(pending) | {x["id"] for x in rows if _in_ranges(x["id"], ranges)}
        scan = after
        has_more = False
        for signal in candidates:
            sid = signal["id"]
            try:
                future = _instant(signal.get("occurred_at") or signal.get("created_at")) > instant
            except (ValueError, TypeError):
                future = False
            if future:
                deferred.add(sid)
                scan = max(scan, sid)
                continue
            if self._signal_visible(caller, signal, instant):
                if len(visible) == limit:
                    has_more = True
                    break
                visible.append(_feed_signal(signal))
                deferred.discard(sid)
            else:
                deferred.add(sid)
            scan = max(scan, sid)
        state = {"after": scan, "pending": sorted(deferred) if len(deferred) <= 32 else []}
        if len(deferred) > 32:
            state["ranges"] = _ranges(deferred)
        next_cursor = "v2:" + base64.urlsafe_b64encode(json.dumps(state, separators=(",", ":")).encode()).decode()
        return {"signals": visible, "next_cursor": next_cursor, "cursor": next_cursor, "has_more": has_more}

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
                    if isinstance(item, dict) and "key" in item and "version" in item and item.get("collection") == signal.get("collection") and set(item.get("zones", [])) == set(signal.get("zones", [])):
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
                ("published_at", lambda a, b: a <= b), ("valid_from", lambda a, b: a <= b), ("valid_to", lambda a, b: a > b),
                ("recorded_until", lambda a, b: a > b)))
        except (ValueError, TypeError):
            return False

    def _save_playbook(self, caller, item):
        if item["status"] == "published":
            from pathlib import Path
            from .vault import load_note
            import hashlib
            root_path = self.index.get_vault_root()
            if not root_path:
                raise ValueError("A synced vault is required")
            if root_path:
                root = Path(root_path).resolve()
                name = hashlib.sha256((item["key"] + "\0" + item["version"]).encode()).hexdigest()
                path = root / "playbooks" / (name + ".md")
                path.parent.mkdir(parents=True, exist_ok=True)
                from .vault import dump_front_matter_value
                fields = {"title": item["title"], "playbook_key": item["key"], "version": item["version"], "published_at": item["published_at"], "collection": item["collection"], "zones": item["zones"], "classification": item["classification"], "approval_status": "approved", "recorded_at": item["recorded_at"], "source_ref": item.get("source_ref", ""), "approver": item.get("approver", ""), "status": "published"}
                for optional in ("valid_from", "valid_to", "recorded_until"):
                    if item.get(optional):
                        fields[optional] = item[optional]
                raw = "---\n" + "".join(f"{k}: {dump_front_matter_value(v)}\n" for k, v in fields.items()) + "---\n" + item["body"] + "\n"
                from .vault import write_new_file
                try:
                    write_new_file(path, raw)
                    created = True
                except FileExistsError:
                    item = self._adopt_publication(path, root, item, raw)
                    created = False
                try:
                    note = load_note(path, root)
                    if note.front_matter.collection != item["collection"] or set(note.front_matter.zones) != set(item["zones"]) or note.front_matter.classification != item["classification"] or note.front_matter.playbook_key != item["key"] or str(note.front_matter.version) != str(item["version"]):
                        raise ValueError("Published playbook metadata changed")
                    self.index.index_note(note)
                except Exception:
                    # Left in place, the next sync would serve a publication that failed.
                    if created:
                        try:
                            published = self._playbooks().get((item["key"], item["version"]), {}).get("status") == "published"
                        except Exception:
                            published = False  # The store is down too; fail closed.
                        if not published:
                            path.unlink(missing_ok=True)
                    raise
                item = {**item, "content_hash": note.content_hash, "citation": {"note_id": note.note_id, "path": str(note.path), "content_hash": note.content_hash, "source_ref": note.front_matter.source_ref}}
        if item["status"] == "published" and self._playbooks().get((item["key"], item["version"]), {}).get("status") != "review":
            raise ValueError("Playbook version is no longer in review")
        self.index.record_signal("playbook_workflow", {"_kognos_signal": {"collection": item["collection"], "zones": item["zones"], "classification": item["classification"], "approval_status": "draft" if item["status"] in ("draft", "review") else "approved", "occurred_at": item["recorded_at"]}, "data": item})
        return dict(item)

    def _adopt_publication(self, path, root, item, raw):
        """Reuse the file left by an interrupted publication of this exact playbook.

        Only the publication time may differ, so the approver who wrote the file
        is the one who can finish publishing it.
        """
        from .vault import load_note
        existing, expected = load_note(path, root), load_note(path, root, data=raw.encode("utf-8"))

        def identity(note):
            fields = asdict(note.front_matter)
            fields.pop("published_at")
            return fields, note.body

        published_at = existing.front_matter.published_at
        if (identity(existing) != identity(expected) or not published_at
                or not _instant(item["recorded_at"]) <= _instant(published_at) <= _instant(item["published_at"])):
            raise ValueError("A different playbook file already exists for this version")
        return {**item, "published_at": published_at}

    def _playbook_gate(self, caller, action, item):
        self.check_access()
        decision = decide(self.gate, action=action, caller=caller, resource=item["key"], tier="institutional", payload=item)
        if decision["outcome"] != "ALLOW":
            raise PermissionError("Kognita gate must allow playbook action")
        return decision

    def create_playbook_draft(self, caller, key, title, body, version, collection, zones, classification="internal", **kwargs):
        if caller.propose_locked or self.propose_locked: raise ProposeLockedError("Proposals are locked")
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
        if caller.propose_locked or self.propose_locked: raise ProposeLockedError("Proposals are locked")
        self._filter(caller)
        self.check_access()
        item = self._playbooks().get((key, version))
        if not item:
            try:
                vault = self._vault_playbook(caller, key, version)
                item = {**vault, "status": "published", "author": "", "collection": caller.collections[0], "zones": caller.zones, "classification": caller.max_classification, "recorded_at": vault.get("published_at")}
                note = self.index.get_note(vault["citation"]["note_id"]) or {}
                item.update(collection=note.get("collection") or item["collection"], zones=note.get("zones") or item["zones"], classification=note.get("classification") or item["classification"])
            except NotFoundError:
                item = None
        if not item or not self._playbook_allowed(caller, item):
            raise NotFoundError("Playbook unavailable")
        if item["status"] != expected:
            raise ValueError("Invalid playbook transition")
        item = dict(item)
        if target == "published":
            if approver is not None and approver != caller.caller_id:
                raise PermissionError("Approver must be the authenticated caller")
            if caller.caller_id.strip() == item["author"].strip():
                raise PermissionError("Independent approver required")
            validate_tier("institutional", {"knowledge_lead_approval": caller.caller_id}, item["author"])
            decision = self._playbook_gate(caller, "publish_playbook", item)
            item.update(published_at=datetime.now(timezone.utc).isoformat(), approver=approver or caller.caller_id,
                        decision_id=decision["decision_id"], evidence_id=decision["evidence_id"])
        elif target == "deprecated":
            decision = self._playbook_gate(caller, "deprecate_playbook", item)
            item.update(deprecation_reason=reason, deprecation_decision_id=decision["decision_id"], deprecation_evidence_id=decision["evidence_id"])
        item["status"] = target
        with self._playbook_lock(key, version):
            # The gate ran unlocked, so the workflow may have moved on since it was read.
            current = self._playbooks().get((key, version))
            if current and current.get("status") != expected:
                raise ValueError("Invalid playbook transition")
            if target == "deprecated":
                item.pop("body", None)
                self._close_published_playbook(caller, item, reason)
            saved = self._save_playbook(caller, item)
        if target == "review" and not caller.allow_drafts:
            # An unpublished draft's text and title are only for callers allowed to read drafts.
            saved = {k: saved[k] for k in ("key", "version", "status") if k in saved}
        return saved

    def _playbook_lock(self, key, version):
        root = self.index.get_vault_root()
        if not root:
            return nullcontext()
        return self._vault_lock(root, key + "\0" + version)

    def _vault_lock(self, root, key):
        from pathlib import Path
        from .vault import file_lock
        name = hashlib.sha256(key.encode()).hexdigest()
        return file_lock(Path(root).resolve() / ".kognos" / "locks" / name)

    def _record_closure(self, event, replacement=None):
        for attempts_left in range(11, -1, -1):
            try:
                self.index.record_end_record(event, replacement)
                return
            except Exception as exc:
                failure = exc
            try:
                # A concurrent sync or rebuild can import the ledger entry before this write.
                if self.index.get_end_record(event["note_id"]) == event:
                    break
            except sqlite3.OperationalError as busy:
                failure = busy
            # It can also hold SQLite's lock past one busy timeout.
            if not attempts_left or not isinstance(failure, sqlite3.OperationalError) or "locked" not in str(failure):
                raise failure
            time.sleep(0.1)
        if replacement is not None and self.index.get_note(replacement.note_id) is None:
            self.index.index_note(replacement)

    def _closure_may_stand(self, event, failure):
        """Whether the index holds this closure, or could not say that it never will."""
        # A sync holding the lock may have read the ledger entry and not yet committed it.
        if isinstance(failure, sqlite3.OperationalError) and "locked" in str(failure):
            return True
        try:
            return self.index.get_end_record(event["note_id"]) == event
        except Exception:
            return True

    def _close_published_playbook(self, caller, item, reason):
        from pathlib import Path
        from .vault import write_end_record, read_end_records
        citation = item.get("citation") or {}
        note_id = citation.get("note_id")
        if not note_id:
            try:
                note_id = self._vault_playbook(caller, item["key"], item.get("version"))["citation"]["note_id"]
            except NotFoundError:
                return
        root = Path(self.index.get_vault_root()).resolve()
        existing = self.index.get_end_record(note_id)
        if existing and _instant(existing["recorded_until"]) <= datetime.now(timezone.utc) and _instant(existing["valid_to"]) <= datetime.now(timezone.utc):
            return
        note = self.index.get_note(note_id) or {}
        now = datetime.now(timezone.utc).isoformat()
        event = {"note_id": note_id, "valid_to": now, "recorded_until": now, "reason": reason or "deprecated",
                 "decision_id": item.get("deprecation_decision_id"), "evidence_id": item.get("deprecation_evidence_id"),
                 "actor": caller.caller_id, "action_at": now, "occurred_at": now,
                 "collection": note.get("collection") or item["collection"], "zones": note.get("zones") or item["zones"],
                 "classification": note.get("classification") or item["classification"],
                 "approval_status": note.get("approval_status") or "approved"}
        from .vault import write_linked_end_record, read_end_record_history
        history = read_end_record_history(root).get(note_id, [])
        if history:
            # An earlier attempt may have written its record and failed before indexing it.
            done = [item for item in history if _instant(item["recorded_until"]) <= datetime.now(timezone.utc) and _instant(item["valid_to"]) <= datetime.now(timezone.utc)]
            if done:
                record = min(done, key=lambda item: (_instant(item["valid_to"]), _instant(item["recorded_until"])))
                if existing is None:  # It never reached the index, so there is no row to replace.
                    self._record_closure(record)
                else:
                    self.index.replace_end_record(record)
                return
            prior = max(history, key=lambda item: _instant(item["recorded_until"]))
            event["prior_recorded_until"] = prior["recorded_until"]
            write_linked_end_record(root, event)
            if existing is None:  # The planned closure never reached the index.
                try:
                    self._record_closure(event)
                except Exception:
                    if self.index.get_end_record(note_id) is None:
                        raise
                    self.index.replace_end_record(event)  # A sync imported the planned closure meanwhile.
            else:
                self.index.replace_end_record(event)
        else:
            write_end_record(root, event)
            self._record_closure(event)

    def submit_playbook_for_review(self, caller, key, version):
        return self._transition_playbook(caller, key, version, "draft", "review")

    def publish_playbook(self, caller, key, version, approver=None):
        return self._transition_playbook(caller, key, version, "review", "published", approver=approver)

    def deprecate_playbook(self, caller, key, version, reason=""):
        return self._transition_playbook(caller, key, version, "published", "deprecated", reason=reason)

    def get_playbook(self, caller, key, version=None, include_draft=False, include_deprecated=False):
        self._filter(caller)
        items = []
        for (k, v), item in self._playbooks().items():
            if k != key or (version is not None and v != version) or not self._playbook_allowed(caller, item):
                continue
            citation = item.get("citation") or {}
            closure = self.index.get_end_record(citation["note_id"]) if citation.get("note_id") and hasattr(self.index, "get_end_record") else None
            closed = bool(closure and _instant(closure["recorded_until"]) <= datetime.now(timezone.utc) and _instant(closure["valid_to"]) <= datetime.now(timezone.utc))
            if closed and item["status"] == "published":
                item = {**item, "status": "deprecated"}
            if item["status"] == "published" and citation.get("note_id") and not any(row["note_id"] == citation["note_id"] for row in self.index.filter_catalog(self._filter(caller, approval_statuses=["approved"]), limit=2**31-1)):
                continue
            if citation.get("note_id"):
                # The vault is canonical: serve its current sections, not the text stored at publication.
                note = self.index.get_note(citation["note_id"])
                if (not note or note["collection"] not in caller.collections or not set(note["zones"]).intersection(caller.zones)
                        or not classification_at_most(note["classification"], caller.max_classification) or note["approval_status"] != "approved"):
                    continue
                try:  # A deprecated version is not in the catalogue, which makes this check for the others.
                    parse_front_matter(note.get("raw_text") or "")
                except ValueError:
                    continue
                item = {**item, "body": self._render(self._sections(note["note_id"], caller)), "content_hash": note["content_hash"],
                        "citation": {**citation, "content_hash": note["content_hash"]}}
            if item["status"] == "published" or item["status"] == "draft" and include_draft and caller.allow_drafts or item["status"] == "deprecated" and include_deprecated:
                items.append(item)
        try:
            vault = self._vault_playbook(caller, key, version)
            workflow = self._playbooks().get((key, vault["version"]))
            closure = self.index.get_end_record(vault["citation"]["note_id"]) if hasattr(self.index, "get_end_record") else None
            closed = bool(closure and _instant(closure["recorded_until"]) <= datetime.now(timezone.utc) and _instant(closure["valid_to"]) <= datetime.now(timezone.utc))
            if (not workflow or workflow.get("status") != "deprecated") and not closed:
                items.append({**vault, "status": "published"})
        except NotFoundError:
            pass
        if not items:
            raise NotFoundError("Playbook unavailable")
        def sort_key(item):
            return (_instant(item.get("published_at") or item.get("recorded_at") or "0001-01-01"), str(item.get("version") or ""))
        return max(items, key=sort_key)

    def propose(self, caller: CallerContext, kind: str, payload: dict) -> dict:
        if caller.propose_locked or self.propose_locked: raise ProposeLockedError("Proposals are locked")
        self._filter(caller)
        self.check_access()
        if kind not in ("working", "relationship", "institutional", "verified_fact") or not isinstance(payload, dict) or not payload:
            raise ValueError("Invalid proposal")
        validate_tier(kind, payload, caller.caller_id)
        decision = decide(self.gate, action="propose", caller=caller, resource=kind, tier=kind, payload=payload)
        proposal_id = str(uuid.uuid4())
        self.index.record_proposal(proposal_id, kind, {**payload, "_kognita_decision": decision}, caller.caller_id)
        return {"proposalId": proposal_id, **decision}

    def apply_writeback(self, caller: CallerContext, tier: str, note, *, _proposal=None) -> dict:
        """Apply a new note to the index after a fresh gate decision."""
        if caller.propose_locked or self.propose_locked: raise ProposeLockedError("Proposals are locked")
        self._filter(caller)
        self.check_access()
        from .writeback import OpenGate
        if (tier == "direct") != isinstance(self.gate, OpenGate):
            raise AccessDeniedError("Direct notes are only for open vaults")
        from .vault import content_hash
        if note.content_hash != content_hash(note.raw_text):
            raise ValueError("Note content hash does not match content")
        from pathlib import Path
        from .vault import load_note
        canonical = load_note(Path("/") / (note.note_id + ".md"), Path("/"), data=note.raw_text.encode("utf-8"))
        if canonical.front_matter != note.front_matter or canonical.body != note.body or canonical.sections != note.sections:
            raise ValueError("Note metadata does not match canonical content")
        if any(not classification_at_most(section.classification, caller.max_classification) for section in canonical.sections):
            raise AccessDeniedError("Note section outside caller scope")
        if any(part.startswith(".") for part in note.note_id.split("/")):
            raise ValueError("Invalid note ID")
        if note.front_matter.playbook_key or note.front_matter.published_at or note.front_matter.collection == "playbooks":
            raise ValueError("Playbook publication requires the playbook workflow")
        if tier == "working" and not note.front_matter.extra.get("expires_at"):
            raise ValueError("Working memory requires expires_at")
        payload = {**asdict(note.front_matter), **note.front_matter.extra, "note_id": note.note_id, "source_ref": note.front_matter.source_ref,
                   "body": note.body, "content_hash": note.content_hash, "collection": note.front_matter.collection,
                   "zones": note.front_matter.zones, "classification": note.front_matter.classification, "approval_status": note.front_matter.approval_status,
                   "playbook_key": note.front_matter.playbook_key, "version": note.front_matter.version, "published_at": note.front_matter.published_at}
        validate_tier(tier, payload, caller.caller_id)
        fm = note.front_matter
        if (fm.collection not in caller.collections or not set(fm.zones).intersection(caller.zones)
                or not classification_at_most(fm.classification, caller.max_classification)):
            raise AccessDeniedError("Note outside caller scope")
        decision = decide(self.gate, action="apply", caller=caller, resource=note.note_id, tier=tier, payload=payload)
        # Recorded once a proposal has created its file. Callers cannot choose a row's ID.
        # It outlives a failed write, so a retry can also match an identical note written since.
        mark = "writing:" + _proposal if _proposal else None
        resumed = bool(mark and self.index.get_proposal(mark))
        existing = self.index.get_note(note.note_id)
        if existing is not None and not (resumed and existing["content_hash"] == note.content_hash):
            raise ValueError("Existing notes cannot be overwritten")
        audit_id = str(uuid.uuid4())
        self.index.record_proposal(audit_id, tier, {**payload, "_kognita_decision": decision}, caller.caller_id)
        from pathlib import Path
        from .vault import load_note, content_hash, write_new_file
        if note.content_hash != content_hash(note.raw_text):
            raise ValueError("Note content hash does not match content")
        root_path = self.index.get_vault_root()
        if not root_path:
            raise ValueError("A synced vault is required")
        root = Path(root_path).resolve()
        path = (root / (note.note_id + ".md")).resolve()
        if not path.is_relative_to(root) or path.relative_to(root).with_suffix("").as_posix() != note.note_id:
            raise ValueError("Invalid note ID")
        path.parent.mkdir(parents=True, exist_ok=True)
        created = False
        try:
            if not (resumed and path.exists()):
                write_new_file(path, note.raw_text)
                created = True
            persisted = load_note(path, root)
            if persisted.content_hash != note.content_hash:
                raise ValueError("Existing notes cannot be overwritten")
            if mark and not resumed:
                self.index.record_proposal(mark, tier, {"note_id": note.note_id, "content_hash": note.content_hash}, caller.caller_id)
            self.index.index_note(persisted)
        except Exception:
            if created:
                path.unlink(missing_ok=True)
            raise
        return {"proposalId": audit_id, **decision}

    @staticmethod
    def _replacement_mark(root, event):
        """Exists once writing this closure's replacement began, so removing the note later does not invite a retry."""
        return root / ".kognos" / "replacements" / hashlib.sha256(json.dumps(event, sort_keys=True).encode()).hexdigest()

    def _publish_replacement(self, root, event, staged, path):
        """Mark first, so a written replacement is never unrecorded; unmark if nothing was written."""
        from .vault import publish_file
        mark = self._replacement_mark(root, event)
        mark.parent.mkdir(parents=True, exist_ok=True)
        mark.touch()
        try:
            publish_file(staged, path)
        except BaseException:
            if not path.exists():
                mark.unlink(missing_ok=True)
            raise

    def append_end_record(self, caller, vault_root, note_id, valid_to=None, recorded_until=None, reason="", supersedes_payload=None):
        """Close a note by appending an auditable vault event."""
        from pathlib import Path
        from .vault import load_note, write_end_record, read_end_record_history, stage_file

        if caller.propose_locked or self.propose_locked: raise ProposeLockedError("Proposals are locked")
        self._filter(caller)
        self.check_access()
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
        original = load_note(source, root)
        if any(not classification_at_most(section.classification, caller.max_classification) for section in original.sections):
            raise AccessDeniedError("Note section outside caller scope")
        validate_tier("institutional", {"knowledge_lead_approval": decision.get("knowledge_lead_approval")}, caller.caller_id)
        if not self.index.get_end_record(note_id) and not read_end_record_history(root).get(note_id):
            end_times(note, valid_to, recorded_until)  # Before locking, so a refused closure leaves no lock file.
        # One closure of a note at a time, so a retry cannot meet a first attempt that is still writing or undoing.
        with self._vault_lock(root, "closure\0" + note_id):
            history = read_end_record_history(root).get(note_id, [])
            unfinished = None  # A supersede that logged the closure but never wrote its replacement.
            if history or self.index.get_end_record(note_id):
                new_id = supersedes_payload.get("note_id") if isinstance(supersedes_payload, dict) else None
                unfinished = next((e for e in history if new_id and e.get("superseding_note_id") == new_id and e.get("actor") == caller.caller_id), None)
                written = bool(unfinished) and (root / (new_id + ".md")).exists()
                if written and not self.index.get_note(new_id):
                    raise ValueError("Note is already closed; its replacement is in the vault but not indexed, so run sync_vault")
                if not unfinished or not unfinished.get("replacement_tracked") or self._replacement_mark(root, unfinished).exists() or written or self.index.get_note(new_id):
                    raise ValueError("Note is already closed")
            closed_at = datetime.now(timezone.utc)  # After the gate, however long it took.
            if unfinished:
                for name, given in (("valid_to", valid_to), ("recorded_until", recorded_until)):
                    if given and _instant(str(given)) != _instant(unfinished[name]):
                        raise ValueError(f"A retry must keep the recorded {name}")
                valid_to, recorded_until = unfinished["valid_to"], unfinished["recorded_until"]
                # The replacement was not known before now, so it is not recorded as if it were.
                recorded_at = max(recorded_until, closed_at.isoformat(), key=_instant)
            else:
                valid_to, recorded_until = end_times(note, valid_to, recorded_until, now=closed_at)
                recorded_at = recorded_until
            replacement_path = None
            replacement = None
            replacement_created = False
            staged = None
            event = {"note_id": note_id, "valid_to": valid_to, "recorded_until": recorded_until, "reason": reason, "decision_id": decision["decision_id"], "evidence_id": decision["evidence_id"], "knowledge_lead_approval": decision.get("knowledge_lead_approval"), "actor": caller.caller_id, "action_at": closed_at.isoformat(), "occurred_at": closed_at.isoformat(), **{k: note[k] for k in ("collection", "zones", "classification", "approval_status")}}
            try:
                if supersedes_payload is not None:
                    if not isinstance(supersedes_payload, dict):
                        raise ValueError("Superseding payload must be an object")
                    allowed = {"note_id", "body", "title", "ontology_class", "owner", "source_ref", "expires_at", "retention_date"}
                    if set(supersedes_payload) - allowed:
                        raise ValueError("Unsupported replacement field")
                    if any(not isinstance(k, str) or not re.fullmatch(r"[a-z_]+", k) for k in supersedes_payload):
                        raise ValueError("Invalid replacement field")
                    new_id = supersedes_payload.get("note_id")
                    if not isinstance(new_id, str) or not new_id or new_id.startswith(".") or any(part in ("", ".", "..") or part.startswith(".") for part in new_id.split("/")):
                        raise ValueError("Invalid replacement note ID")
                    replacement_path = (root / (new_id + ".md")).resolve()
                    if not replacement_path.is_relative_to(root) or not replacement_path.parent.is_dir() or self.index.get_note(new_id):
                        raise ValueError("Invalid or existing replacement")
                    fields = {key: getattr(original.front_matter, key) for key in ("title", "ontology_class", "collection", "classification", "owner", "source_ref", "approval_status", "retention_date") if getattr(original.front_matter, key) is not None}
                    fields.update(zones=note["zones"], valid_from=valid_to, recorded_at=recorded_at, supersedes=note_id)
                    if original.front_matter.extra.get("expires_at"):
                        fields["expires_at"] = original.front_matter.extra["expires_at"]
                    fields.update({k: v for k, v in supersedes_payload.items() if k not in ("note_id", "body", "supersedes", "valid_from", "recorded_at", "valid_to", "recorded_until")})
                    if fields["collection"] not in caller.collections or not set(fields["zones"]).intersection(caller.zones) or not classification_at_most(fields["classification"], caller.max_classification):
                        raise AccessDeniedError("Replacement outside caller scope")
                    overrides = original.front_matter.sections
                    from .vault import dump_front_matter_value
                    section_yaml = "sections:\n" + "".join(f"  - anchor: {dump_front_matter_value(x.anchor)}\n    classification: {dump_front_matter_value(x.classification)}\n" for x in overrides) if overrides else ""
                    text = "---\n" + "".join(f"{k}: {dump_front_matter_value(v)}\n" for k, v in fields.items()) + section_yaml + "---\n" + str(supersedes_payload.get("body", "")) + "\n"
                    if replacement_path.exists():
                        raise ValueError("Replacement already exists")
                    replacement = load_note(replacement_path, root, data=text.encode("utf-8"))
                    fm = replacement.front_matter
                    if fm.collection != note["collection"] or set(fm.zones) != set(note["zones"]) or fm.classification != note["classification"] or fm.approval_status != note["approval_status"]:
                        raise AccessDeniedError("Replacement scope changed")
                    if fm.playbook_key or fm.published_at:
                        raise AccessDeniedError("Replacement introduced playbook publication")
                    if original.front_matter.extra.get("expires_at") and fm.extra.get("expires_at") != original.front_matter.extra.get("expires_at"):
                        raise AccessDeniedError("Replacement dropped expiry")
                    if original.front_matter.retention_date and (not fm.retention_date or _instant(fm.retention_date) < _instant(original.front_matter.retention_date)):
                        raise AccessDeniedError("Replacement dropped retention")
                    if fm.collection == "playbooks" or fm.playbook_key:
                        raise AccessDeniedError("Replacement cannot publish a playbook")
                    original_classes = {x.anchor: x.classification for x in original.sections}
                    replacement_classes = {x.anchor: x.classification for x in replacement.sections}
                    if any(anchor not in replacement_classes or not classification_at_most(level, replacement_classes[anchor]) for anchor, level in original_classes.items() if level != original.front_matter.classification):
                        raise AccessDeniedError("Replacement lowers section classification")
                    event["superseding_note_id"] = new_id
                    event["replacement_tracked"] = True  # A mark says when its replacement was written.
                if replacement is not None:
                    staged = stage_file(replacement_path, text)
                if unfinished:
                    # The closure already stands: only the replacement is written, and it stays.
                    self.index.record_proposal(str(uuid.uuid4()), "institutional", {**payload, "content_hash": replacement.content_hash, "_kognita_decision": decision}, caller.caller_id)
                    self._publish_replacement(root, unfinished, staged, replacement_path)
                    if self.index.get_end_record(note_id):
                        self.index.index_note(replacement)
                    else:
                        self._record_closure(unfinished, replacement)
                    return {**unfinished, "retry_decision_id": decision["decision_id"], "retry_evidence_id": decision["evidence_id"]}
                ledger_path = write_end_record(root, event)
                try:
                    if replacement is not None:
                        self._publish_replacement(root, event, staged, replacement_path)
                        replacement_created = True
                    self._record_closure(event, replacement)
                except Exception as exc:
                    if self._closure_may_stand(event, exc):
                        replacement_created = False  # The closure stands; keep its files.
                        raise
                    if replacement_created:
                        replacement_path.unlink(missing_ok=True)
                        replacement_created = False
                    ledger_path.unlink()
                    raise
            except Exception:
                if replacement_created:
                    replacement_path.unlink()
                raise
            finally:
                if staged is not None:
                    staged.unlink(missing_ok=True)
            return event

    def apply_proposal(self, caller, proposal_id, note):
        if caller.propose_locked or self.propose_locked: raise ProposeLockedError("Proposals are locked")
        root = self.index.get_vault_root()
        if not self.index.get_proposal(proposal_id):  # Before locking, so an unknown ID leaves no lock file.
            raise NotFoundError("Proposal unavailable")
        # One apply of a proposal at a time; the row is read again once it is ours.
        with self._vault_lock(root, "proposal\0" + str(proposal_id)) if root else nullcontext():
            row = self.index.get_proposal(proposal_id)
            if not row or proposal_id.startswith("writing:"):
                raise NotFoundError("Proposal unavailable")
            payload = row["payload"]
            if row["submitted_by"] != caller.caller_id:
                raise AccessDeniedError("Proposal does not match note")
            bound = False
            if payload.get("note_id") != note.note_id or payload.get("content_hash") != note.content_hash:
                raise AccessDeniedError("Proposal is not bound to a note")
            if "text" in payload and payload.get("text") not in (note.body, note.body.strip()):
                raise AccessDeniedError("Proposal does not match note")
            if "body" in payload and payload.get("body") != note.body:
                raise AccessDeniedError("Proposal does not match note")
            for key in ("collection", "zones", "classification", "approval_status"):
                if key in payload and payload.get(key) != getattr(note.front_matter, key):
                    raise AccessDeniedError("Proposal scope does not match note")
            if payload.get("_applied"):
                raise AccessDeniedError("Proposal already applied")
            result = self.apply_writeback(caller, row["kind"], note, _proposal=proposal_id)
            self.index.mark_proposal_applied(proposal_id)
            self.index.record_proposal(str(uuid.uuid4()), row["kind"], {**payload, "_applied": True, "_proposal_id": proposal_id, "_applied_note_id": note.note_id, "_applied_content_hash": note.content_hash}, caller.caller_id)
            return {**result, "proposalId": proposal_id}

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
    service.check_access()
    return getattr(service, tool_name)(caller, **arguments)
