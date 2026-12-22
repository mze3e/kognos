"""Factories for index backends with optional dependencies."""
from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ..index import IndexBackend


def create_index_backend(backend: str = "sqlite", **kwargs) -> IndexBackend:
    """Create an index backend, loading optional adapters only on demand."""
    if backend == "sqlite":
        from ..index import SqliteIndex

        return SqliteIndex(**kwargs)
    if backend == "postgres":
        from .postgres import PostgresAgeIndexBackend

        return PostgresAgeIndexBackend(**kwargs)
    if backend == "neo4j":
        from .neo4j import Neo4jIndexBackend

        return Neo4jIndexBackend(**kwargs)
    raise ValueError(f"Unknown index backend: {backend}")


__all__ = ["create_index_backend"]
