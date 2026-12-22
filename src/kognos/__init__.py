"""Kognos: governed knowledge and context layer for AI agents.

Part of the Kognita ecosystem. This is an early alpha scaffold.
"""

from __future__ import annotations

__version__ = "0.1.0"

NAME = "Kognos"
STATUS = "early alpha"


def describe() -> dict[str, str]:
    """Return a short description of this package and its release status."""
    return {
        "name": NAME,
        "version": __version__,
        "status": STATUS,
        "summary": (
            "Governed knowledge and context layer for AI agents. "
            "Markdown vault in Git, zero-Docker embedded SQLite index, "
            "and Kognita-enforced MCP access."
        ),
        "homepage": "https://github.com/mze3e/kognos",
    }


__all__ = ["NAME", "STATUS", "__version__", "describe"]

from .index import IndexBackend, SqliteIndex, check_fts5_available
from .adapters import create_index_backend
from .models import CallerContext, CatalogFilter, Classification, ApprovalStatus
from .service import FirmBrainService, KognosService, MCP_TOOLS, dispatch_mcp_tool
from .vault import load_note, load_vault

__all__ += ["IndexBackend", "SqliteIndex", "check_fts5_available", "CallerContext", "CatalogFilter", "Classification", "ApprovalStatus", "FirmBrainService", "KognosService", "MCP_TOOLS", "dispatch_mcp_tool", "load_note", "load_vault"]
__all__ += ["create_index_backend"]

from .ontology import (OntologyPack, EntityType, PropertyShape, RelationType, ShaclShape,
                       ValidationReport, ValidationViolation, load_ontology_pack,
                       register_ontology_pack, validate_entity, validate_relation, validate_note)
from .entities import EntityRegistry, Resolution, normalize_name
from .review import ReviewQueue
from .ingestion import IngestionMode, IngestionPipeline, IngestionResult

__all__ += ["OntologyPack", "EntityType", "PropertyShape", "RelationType", "ShaclShape",
            "ValidationReport", "ValidationViolation", "load_ontology_pack", "register_ontology_pack",
            "validate_entity", "validate_relation", "validate_note", "EntityRegistry", "Resolution",
            "normalize_name", "ReviewQueue", "IngestionMode", "IngestionPipeline", "IngestionResult"]

from .writeback import GateDecision, KognitaGate
__all__ += ["GateDecision", "KognitaGate"]
