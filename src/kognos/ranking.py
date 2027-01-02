"""Offline hybrid scores over a caller-authorized, ordered set of passages."""
from __future__ import annotations

from array import array
from math import hypot, isfinite, fsum
import re
from typing import Iterable, Sequence


def _tokens(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]{2,}", text.lower()))


def score_passages(query: str, vector: Sequence[float],
                   passages: Iterable[tuple[str, str, bytes | None]], *, damaged: str = "raise",
                   numpy_compat: bool = False) -> list[float]:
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
    matrix = []
    positions = []
    if numpy_compat:
        import numpy as np
        query_row = np.asarray(vector, dtype=np.float64)
        query_norm = float(np.linalg.norm(query_row))
        if not isfinite(query_norm):
            raise ValueError("Non-finite query norm")
        if query_norm:
            query_row = query_row / query_norm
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
        if numpy_compat and query_norm and len(row) == len(vector):
            values = np.asarray(row, dtype=np.float64)
            length = float(np.linalg.norm(values))
            positions.append(len(scores))
            matrix.append(values / length if length else values)
        elif not numpy_compat and norm and len(row) == len(vector):
            length = hypot(*row)
            if not isfinite(length):
                raise ValueError("Non-finite passage embedding")
            if length:
                cosine = fsum((x / norm) * (y / length) for x, y in zip(vector, row))
        scores.append(0.6 * cosine + 0.4 * lexical)
    if matrix:
        # BLAS reduction order matters even for mathematically equal vectors.
        # Keep the exact authorized batch shape, including zero vectors.
        for index, score in zip(positions, np.asarray(matrix) @ query_row):
            scores[index] += 0.6 * float(score)
    return scores
