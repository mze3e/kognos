"""Offline SQLite snapshots for scoring caller-selected passage content.

The owner supplies exact passage keys in candidate order. This module does
not enumerate a corpus for a caller or select candidates on their behalf.
"""
from __future__ import annotations

from array import array
from contextlib import closing
from dataclasses import dataclass
import hashlib
import json
from itertools import islice
from math import isfinite
import os
from pathlib import Path
import sqlite3
import sys
from tempfile import TemporaryDirectory
from typing import Iterable

from .ranking import score_passages

Passage = tuple[str, str, bytes | None]


def passage_key(title: str, body: str, embedding: bytes | None) -> bytes:
    """Identify one exact scoring input, including a missing vector."""
    if not isinstance(title, str) or not isinstance(body, str):
        raise ValueError("Expected text")
    if embedding is not None and not isinstance(embedding, bytes):
        raise ValueError("Expected float32 bytes")
    digest = hashlib.sha256(json.dumps(
        [title, body, embedding is None], separators=(",", ":")).encode("ascii"))
    digest.update(embedding or b"")
    return digest.digest()


@dataclass(frozen=True)
class PassageStore:
    """One immutable generation, with the native float32 model it was built for."""
    path: Path
    model: str
    dimension: int

    def __post_init__(self):
        if (not isinstance(self.model, str) or not self.model.strip()
                or type(self.dimension) is not int or self.dimension < 1):
            raise ValueError("Expected model and dimension")
        object.__setattr__(self, "path", Path(self.path).absolute())

    def _metadata(self):
        return (1, self.model, self.dimension, sys.byteorder)

    def build(self, passages: Iterable[Passage]) -> int:
        """Publish a new generation only after all inputs validate. Never replace a file."""
        with TemporaryDirectory(dir=self.path.parent) as temp:
            staged = Path(temp) / "snapshot.sqlite"
            with closing(sqlite3.connect(staged)) as db, db:
                db.execute("CREATE TABLE generation(version INTEGER, model TEXT, dimension INTEGER, endian TEXT)")
                db.execute("INSERT INTO generation VALUES (?,?,?,?)", self._metadata())
                db.execute("CREATE TABLE passage (key BLOB PRIMARY KEY, title TEXT, body TEXT, vector BLOB)")
                count = 0
                for title, body, vector in passages:
                    key = passage_key(title, body, vector)
                    if vector is not None and (len(vector) != self.dimension * 4
                            or not all(map(isfinite, array("f", vector)))):
                        raise ValueError("Incompatible passage embedding")
                    db.execute("INSERT INTO passage VALUES (?,?,?,?) ON CONFLICT(key) DO NOTHING",
                               (key, title, body, vector))
                    count += 1
                if not count:
                    raise ValueError("No passages to migrate")
            staged.chmod(0o600)
            os.link(staged, self.path)
        return count

    def _rows(self, keys: Iterable[bytes]):
        with closing(sqlite3.connect(self.path.as_uri() + "?mode=ro", uri=True)) as db:
            db.execute("BEGIN")
            if db.execute("SELECT version, model, dimension, endian FROM generation").fetchall() != [self._metadata()]:
                raise ValueError("Incompatible passage snapshot")
            # Keep SQL parameter count bounded. Preserve every input position
            # (including repeats) for the scorer's exact matrix reduction order.
            pending = iter(keys)
            while batch := list(islice(pending, 256)):
                unique = tuple(dict.fromkeys(batch))
                slots = ",".join("?" for _ in unique)
                fetched = {}
                for key, title, body, vector in db.execute(
                        f"SELECT key, title, body, vector FROM passage WHERE key IN ({slots})", unique):
                    if passage_key(title, body, vector) != key:
                        raise ValueError("Rebuild the passage snapshot")
                    fetched[key] = title, body, vector
                if len(fetched) != len(unique):
                    raise ValueError("Rebuild the passage snapshot")
                for key in batch:
                    yield fetched[key]

    def score(self, query, vector, keys, *, numpy_compat=False):
        """Fetch only selected rows. Preserve repeats and the caller's tie order."""
        if len(vector) != self.dimension:
            raise ValueError("Incompatible query dimension")
        with closing(self._rows(keys)) as rows:
            return score_passages(query, vector, rows, numpy_compat=numpy_compat)
