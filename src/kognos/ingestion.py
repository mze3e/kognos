"""Staged ingestion. Outputs are candidates, never canonical vault writes."""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum
import re
from typing import Any, Callable

from .entities import EntityRegistry
from .models import VaultNote, classification_rank
from .ontology import OntologyPack, ValidationReport, load_ontology_pack, validate_entity, validate_note, validate_relation
from .review import ReviewQueue
from .vault import content_hash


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
    def __init__(self, pack: OntologyPack | Any, registry: EntityRegistry, review_queue: ReviewQueue, extractor: Callable[[VaultNote], dict] | None = None):
        self.pack = load_ontology_pack(pack)
        self.registry = registry
        self.review_queue = review_queue
        self.extractor = extractor

    def ingest(self, note: VaultNote, mode: IngestionMode | str, *, extraction: dict | None = None, verified: bool = False) -> IngestionResult:
        mode = IngestionMode(mode)
        # Staged output cannot inherit an approved state from an input note.
        result = IngestionResult(mode, note.note_id, "draft", content_hash(note.raw_text), note.front_matter)
        if mode == IngestionMode.LIGHT:
            names = [x.name for x in self.pack.entity_types]
            for section in note.sections:
                words = re.findall(r"[\w]+", section.body.casefold())
                counts = {w: words.count(w) for w in set(words) if len(w) > 3}
                result.tags.append({"anchor": section.anchor, "classification": section.classification, "ontology_classes": [n for n in names if re.search(r"\b" + re.escape(n) + r"\b", section.body, re.I)], "keywords": sorted(counts, key=lambda w: (-counts[w], w))[:10]})
            return result
        if mode == IngestionMode.MEDIUM:
            # Match longest aliases first and never resolve an ambiguous name by guessing.
            aliases = self.registry.conn.execute("SELECT DISTINCT alias FROM entity_aliases ORDER BY length(alias) DESC, alias").fetchall()
            occupied: list[tuple[int, int]] = []
            for row in aliases:
                alias = row[0]
                resolution = self.registry.resolve(alias)
                for match in re.finditer(r"(?<!\w)" + re.escape(alias) + r"(?!\w)", note.body, re.I):
                    if any(match.start() < end and match.end() > start for start, end in occupied):
                        continue
                    occupied.append(match.span())
                    result.links.append({"mention": match.group(), "ontology_class": self.registry.get(resolution.entity_id)["ontology_class"] if resolution.entity_id else None, "entity_id": resolution.entity_id, "status": resolution.status, "candidates": list(resolution.candidates), "wikilink": f"[[{resolution.entity_id}|{match.group()}]]" if resolution.entity_id else None, "relation": "mentions"})
            return result
        data = extraction if extraction is not None else (self.extractor(note) if self.extractor else {})
        if not isinstance(data, dict) or not isinstance(data.get("entities", []), list) or not isinstance(data.get("relations", []), list):
            raise ValueError("Extraction must contain entity and relation lists")
        result.entities = [dict(e) for e in data.get("entities", [])]
        result.relations = [dict(r) for r in data.get("relations", [])]
        report = validate_note(note, self.pack)
        for entity in result.entities:
            # Extraction cannot lower the source document's effective classification.
            try:
                if classification_rank(entity.get("classification", "")) < max(classification_rank(c) for c in [note.front_matter.classification, *(s.classification for s in note.sections)]):
                    report.add("ontology", "classification", "Entity classification is below its source", entity.get("id"), note.note_id)
            except ValueError:
                pass
            er = validate_entity(entity, self.pack, note_id=note.note_id)
            report.violations.extend(er.violations)
            name = entity.get("properties", {}).get("name") if isinstance(entity.get("properties"), dict) else None
            if isinstance(name, str):
                resolution = self.registry.resolve(name, entity.get("ontology_class"))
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
            result.review_id = self.review_queue.enqueue({"note_id": note.note_id, "content_hash": result.content_hash, "entities": result.entities, "relations": result.relations, "verified": verified}, report, collection=note.front_matter.collection, zones=note.front_matter.zones, classification=ceiling)
        return result
