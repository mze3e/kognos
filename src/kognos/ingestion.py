"""Staged ingestion. Outputs are candidates, never canonical vault writes."""
from __future__ import annotations

from dataclasses import dataclass, field
from collections import Counter
from enum import StrEnum
import re
from bisect import bisect_left, bisect_right
from typing import Any, Callable

from .entities import EntityRegistry
from .models import VaultNote, classification_rank
from .ontology import OntologyPack, ValidationReport, load_ontology_pack, validate_entity, validate_note, validate_relation
from .review import ReviewQueue
from .vault import content_hash, is_active_at


_INLINE_OPENER = re.compile(r"\[\[|`+")


def _inline_spans(text: str) -> list[tuple[int, int]]:
    """Spans of wikilinks and inline code, found without backtracking."""
    runs: dict[int, list[int]] = {}
    for run in re.finditer(r"`+", text):
        runs.setdefault(len(run.group()), []).append(run.start())
    spans, position, links_close = [], 0, True
    while opener := _INLINE_OPENER.search(text, position):
        start = opener.start()
        if opener.group() == "[[":
            end = text.find("]]", start + 2) if links_close else -1
            if end < 0:
                links_close, position = False, start + 1
                continue
            position = end + 2
            spans.append((start, position))
            continue
        position = opener.end()
        # The longest opener, up to the whole run, that a later equal run closes.
        for length in range(len(opener.group()), 0, -1):
            later = runs.get(length)
            if later and later[-1] > start:
                position = later[bisect_right(later, start)] + length
                spans.append((start, position))
                break
    return spans


class IngestionMode(StrEnum):
    DEEP = "deep"
    MEDIUM = "medium"
    LIGHT = "light"


@dataclass
class IngestionResult:
    mode: IngestionMode
    note_id: str
    approval_status: str
    content_hash: str
    front_matter: Any
    report: ValidationReport = field(default_factory=ValidationReport)
    entities: list[dict] = field(default_factory=list)
    relations: list[dict] = field(default_factory=list)
    links: list[dict] = field(default_factory=list)
    tags: list[dict] = field(default_factory=list)
    review_id: str | None = None


class IngestionPipeline:
    def __init__(self, pack: OntologyPack | Any, registry: EntityRegistry, review_queue: ReviewQueue, extractor: Callable[[VaultNote], dict] | None = None, *, remote_max_classification: str | None = None):
        self.pack = load_ontology_pack(pack)
        self.registry = registry
        self.review_queue = review_queue
        self.extractor = extractor
        self.remote_max_classification = remote_max_classification

    def ingest(self, note: VaultNote, mode: IngestionMode | str, *, extraction: dict | None = None, verified: bool = False, verifier: str | None = None, source_ref: str | None = None, submitted_by: str | None = None) -> IngestionResult:
        from .ontology import check_note_pack
        check_note_pack(note, self.pack)
        mode = IngestionMode(mode)
        # Staged output cannot inherit an approved state from an input note.
        result = IngestionResult(mode, note.note_id, "draft", content_hash(note.raw_text), note.front_matter)
        if mode == IngestionMode.LIGHT:
            names = [x.name for x in self.pack.entity_types]
            for section in note.sections:
                words = re.findall(r"[\w]+", section.body.casefold())
                counts = Counter(w for w in words if len(w) > 3)
                result.tags.append({"anchor": section.anchor, "classification": section.classification, "ontology_classes": [n for n in names if re.search(r"\b" + re.escape(re.sub(r"(?<=[a-z])(?=[A-Z])", " ", n)) + r"\b", section.body, re.I)], "keywords": sorted(counts, key=lambda w: (-counts[w], w))[:10]})
            return result
        if mode == IngestionMode.MEDIUM:
            # Resolve within each source section and protect existing Markdown.
            aliases = self.registry.conn.execute("SELECT DISTINCT alias FROM entity_aliases ORDER BY length(alias) DESC, alias").fetchall()
            for section in note.sections:
                text = section.body
                protected = []
                fence = None
                offset = 0
                for line in text.splitlines(keepends=True):
                    marker = re.match(r"^ {0,3}(`{3,}|~{3,})", line)
                    if fence:
                        protected.append((offset, offset + len(line)))
                        if marker and marker.group(1)[0] == fence[0] and len(marker.group(1)) >= len(fence) and not line[marker.end():].strip():
                            fence = None
                    elif marker:
                        fence = marker.group(1)
                        protected.append((offset, offset + len(line)))
                    offset += len(line)
                protected.extend(_inline_spans(text))
                starts, ends = [], []  # Disjoint, sorted spans that links must avoid.
                for start, end in sorted(protected):
                    if ends and start < ends[-1]:
                        ends[-1] = max(ends[-1], end)
                    else:
                        starts.append(start)
                        ends.append(end)
                for row in aliases:
                    alias = row[0]
                    resolution = self.registry.resolve(alias, collection=note.front_matter.collection, zones=note.front_matter.zones, max_classification=section.classification)
                    if resolution.status == "unmatched":
                        continue
                    pattern = r"\s+".join(re.escape(part) for part in alias.split())
                    if not pattern:
                        continue
                    for match in re.finditer(r"(?<!\w)" + pattern + r"(?!\w)", text, re.I):
                        before = bisect_left(starts, match.end())
                        if before and ends[before - 1] > match.start():
                            continue
                        starts.insert(before, match.start())
                        ends.insert(before, match.end())
                        entity = self.registry.get(resolution.entity_id) if resolution.entity_id else None
                        target = entity["provenance"].get("note_id") if entity else None
                        target = target if isinstance(target, str) and target.strip() else resolution.entity_id
                        result.links.append({"mention": match.group(), "anchor": section.anchor, "classification": section.classification, "ontology_class": entity["ontology_class"] if entity else None, "entity_id": resolution.entity_id, "target_note_id": target, "status": resolution.status, "candidates": list(resolution.candidates), "wikilink": f"[[{target}|{match.group()}]]" if target else None, "relation": "mentions"})
            return result
        if note.front_matter.approval_status == "withdrawn" or not is_active_at(note):
            raise ValueError("Cannot ingest inactive or withdrawn note")
        if verified and (not verifier or not verifier.strip() or not source_ref or not source_ref.strip() or not isinstance(submitted_by, str) or not submitted_by.strip() or verifier.strip() == submitted_by.strip()):
            raise ValueError("Verified ingestion requires verifier and source reference")
        if extraction is None and self.extractor and getattr(self.extractor, "is_local", False) is not True:
            ceiling = self.remote_max_classification
            if ceiling is None or note.front_matter.approval_status != "approved" or any(classification_rank(s.classification) > classification_rank(ceiling) for s in note.sections) or classification_rank(note.front_matter.classification) > classification_rank(ceiling):
                raise ValueError("Remote extraction requires explicit egress authorization")
        data = extraction if extraction is not None else (self.extractor(note) if self.extractor else {})
        if not isinstance(data, dict) or not isinstance(data.get("entities", []), list) or not isinstance(data.get("relations", []), list):
            raise ValueError("Extraction must contain entity and relation lists")
        result.entities = [dict(e) for e in data.get("entities", [])]
        result.relations = [dict(r) for r in data.get("relations", [])]
        report = ValidationReport()
        if not result.entities and not result.relations:
            report.add("ontology", "extraction", "Extraction is empty", note_id=note.note_id)
        for entity in result.entities:
            entity.pop("resolution", None)
            props = entity.get("properties")
            if isinstance(props, dict) and isinstance(props.get("name"), list) and len(props["name"]) == 1:
                props["name"] = props["name"][0]
            entity["resolution"] = {"status": "unmatched", "entity_id": None, "candidates": []}
            anchor = entity.get("anchor")
            matching_section = next((s for s in note.sections if s.anchor == anchor), None)
            if anchor is not None and matching_section is None:
                report.add("ontology", "anchor", "Unknown section anchor", entity.get("id"), note.note_id)
            source_classification = matching_section.classification if matching_section else max([note.front_matter.classification, *(s.classification for s in note.sections)], key=classification_rank)
            # Extraction cannot lower the source document's effective classification.
            try:
                if classification_rank(entity.get("classification", "")) < classification_rank(source_classification):
                    report.add("ontology", "classification", "Entity classification is below its source", entity.get("id"), note.note_id)
            except (ValueError, TypeError):
                pass
            er = validate_entity(entity, self.pack, note_id=note.note_id)
            report.violations.extend(er.violations)
            name = entity.get("properties", {}).get("name") if isinstance(entity.get("properties"), dict) else None
            if isinstance(name, str):
                resolution = self.registry.resolve(name, entity.get("ontology_class") if isinstance(entity.get("ontology_class"), str) else None, collection=note.front_matter.collection, zones=note.front_matter.zones, max_classification=source_classification)
                entity["resolution"] = {"status": resolution.status, "entity_id": resolution.entity_id, "candidates": list(resolution.candidates)}
                if resolution.status == "ambiguous":
                    report.add("resolution", "name", "Ambiguous entity match", entity.get("id"), note.note_id)
        ids = [e.get("id") for e in result.entities]
        if any(not isinstance(i, str) or not i for i in ids) or len(ids) != len(set(ids)):
            report.add("ontology", "entity.id", "Extracted entity IDs must be unique and nonempty", note_id=note.note_id)
        entities = {e.get("id"): e for e in result.entities if isinstance(e.get("id"), str)}
        for relation in result.relations:
            report.violations.extend(validate_relation(relation, entities, self.pack, note_id=note.note_id).violations)
        report.conforms = not report.violations
        result.report = report
        if not report.conforms or not verified:
            result.approval_status = "in_review"
            # The queue contains the entire note candidate, so use the highest section classification.
            ceiling = max([note.front_matter.classification, *(s.classification for s in note.sections), *(e.get("classification") for e in result.entities if e.get("classification") in ("public", "internal", "confidential", "restricted"))], key=classification_rank)
            result.review_id = self.review_queue.enqueue({"note_id": note.note_id, "path": str(note.path), "source_path": str(getattr(note, "source_path", note.path.resolve())), "content_hash": result.content_hash, "pack": {"name": self.pack.name, "version": getattr(self.pack, "version", None)}, "valid_from": note.front_matter.valid_from, "valid_to": note.front_matter.valid_to, "recorded_at": note.front_matter.recorded_at, "recorded_until": note.front_matter.recorded_until, "source_ref": note.front_matter.source_ref, "section_anchors": [s.anchor for s in note.sections], "entities": result.entities, "relations": result.relations, "verified": verified}, report, collection=note.front_matter.collection, zones=note.front_matter.zones, classification=ceiling, submitted_by=submitted_by)
        if verified and report.conforms:
            from datetime import datetime, timezone
            from uuid import uuid4
            with self.review_queue.conn:
                self.review_queue.conn.execute("INSERT INTO verification_audit VALUES (?, ?, ?, ?, ?, ?)", (str(uuid4()), note.note_id, result.content_hash, verifier, source_ref, datetime.now(timezone.utc).isoformat()))
        return result
