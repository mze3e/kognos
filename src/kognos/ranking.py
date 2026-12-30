"""Offline hybrid scores over a caller-authorized, ordered set of passages."""
from __future__ import annotations

from array import array
from math import hypot, isfinite, fsum
import re
from typing import Iterable, Sequence


def _tokens(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]{2,}", text.lower()))


def score_passages(query: str, vector: Sequence[float],
                   passages: Iterable[tuple[str, str, bytes | None]], *, damaged: str = "raise") -> list[float]:
    """Return one score per supplied passage, without consulting a global index.

    Embeddings use native float32 storage. Missing or stale dimensions
    contribute only lexical overlap during a rolling reindex.
    """
    if damaged not in {"raise", "lexical"}:
        raise ValueError("Unknown vector damage policy")
    words = _tokens(query)
    norm = hypot(*vector)
    if not isfinite(norm):
        raise ValueError("Non-finite query embedding")
    scores = []
    for title, body, blob in passages:
        row = array("f")
        if blob is not None:
            try:
                row.frombytes(blob)
                if not all(map(isfinite, row)):
                    raise ValueError("Non-finite passage embedding")
            except ValueError:
                if damaged == "raise":
                    raise
                row = array("f")
        lexical = len(words & _tokens(title + " " + body)) / len(words) if words else 0.0
        cosine = 0.0
        if norm and len(row) == len(vector):
            length = hypot(*row)
            if not isfinite(length):
                raise ValueError("Non-finite passage embedding")
            if length:
                cosine = fsum((x / norm) * (y / length) for x, y in zip(vector, row))
        scores.append(0.6 * cosine + 0.4 * lexical)
    return scores
