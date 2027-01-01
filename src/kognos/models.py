"""Public data models for vault records and governed retrieval."""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path
from typing import Any


class Classification(StrEnum):
    PUBLIC = "public"
    INTERNAL = "internal"
    CONFIDENTIAL = "confidential"
    RESTRICTED = "restricted"


class ApprovalStatus(StrEnum):
    DRAFT = "draft"
    IN_REVIEW = "in_review"
    APPROVED = "approved"
    WITHDRAWN = "withdrawn"


CLASSIFICATIONS = tuple(item.value for item in Classification)


def classification_at_most(value: str, ceiling: str) -> bool:
    return CLASSIFICATIONS.index(value) <= CLASSIFICATIONS.index(ceiling)


def classification_rank(value: str) -> int:
    return CLASSIFICATIONS.index(value)


@dataclass
class SectionOverride:
    anchor: str
    classification: str


@dataclass
class NoteSection:
    anchor: str
    heading: str
    level: int
    body: str
    classification: str


@dataclass
class TypedLink:
    source_id: str
    target: str
    relation: str = "links_to"


@dataclass
class NoteFrontMatter:
    ontology_class: str = ""
    collection: str = ""
    classification: str = "internal"
    sections: list[SectionOverride] = field(default_factory=list)
    zones: list[str] = field(default_factory=list)
    owner: str = ""
    source_ref: str = ""
    approval_status: str = "draft"
    retention_date: str | None = None
    supersedes: str | None = None
    content_hash: str | None = None
    valid_from: str | None = None
    valid_to: str | None = None
    recorded_at: str | None = None
    recorded_until: str | None = None
    title: str | None = None
    playbook_key: str | None = None
    version: str | None = None
    published_at: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass
class VaultNote:
    note_id: str
    path: Path
    front_matter: NoteFrontMatter
    body: str
    sections: list[NoteSection]
    links: list[TypedLink]
    content_hash: str
    raw_text: str
    _vault_root: Path | None = field(default=None, repr=False, compare=False)


@dataclass
class CallerContext:
    caller_id: str
    purpose: str
    collections: list[str]
    zones: list[str]
    max_classification: str
    allow_drafts: bool = False
    propose_locked: bool = False


@dataclass
class CatalogFilter:
    collections: list[str] | None = None
    zones: list[str] | None = None
    max_classification: str = "restricted"
    approval_statuses: list[str] | None = None
    allow_drafts: bool = False
    ontology_class: str | None = None
    owner: str | None = None
    as_of_valid: str | None = None
    as_of_recorded: str | None = None


@dataclass
class SearchHit:
    note_id: str
    path: str
    anchor: str
    title: str
    classification: str
    content_hash: str
    body: str
    score: float


@dataclass
class NeighbourHit:
    note_id: str
    source_id: str
    relation: str
    hops: int
    path: list[str] = field(default_factory=list)
    edges: list[dict[str, Any]] = field(default_factory=list)
    citations: list[dict[str, Any]] = field(default_factory=list)


@dataclass
class Playbook:
    key: str
    title: str
    body: str
    version: str | None
    published_at: str | None


@dataclass
class Signal:
    note_id: str
    kind: str
    timestamp: str


@dataclass
class Proposal:
    proposal_id: str
    kind: str
    payload: dict[str, Any]


@dataclass
class TruthMapEntry:
    question_class: str
    owner: str
    collection: str
    system: str = "Kognibase"
    zones: list[str] = field(default_factory=list)


@dataclass
class HealthStatus:
    status: str
    fts5_available: bool
    sqlite_version: str
    note_count: int
    section_count: int
    edge_count: int
    last_indexed_at: str | None
    backend: str
    vault_root: str | None
    db_path: str
