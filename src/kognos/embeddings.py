"""Optional embedding providers, with a deterministic offline default."""
from __future__ import annotations

import hashlib
import math
import re
from typing import Protocol, Sequence


class EmbeddingProvider(Protocol):
    model_name: str
    dimensions: int

    def embed_texts(self, texts: Sequence[str]) -> list[list[float]]: ...
    def embed_query(self, text: str) -> list[float]: ...


class HashEmbeddingProvider:
    is_local = True
    def __init__(self, dimensions: int = 256):
        if dimensions < 1:
            raise ValueError("dimensions must be positive")
        self.dimensions = dimensions
        self.model_name = "hash-sha256-v1"

    def embed_texts(self, texts: Sequence[str]) -> list[list[float]]:
        result = []
        for text in texts:
            vector = [0.0] * self.dimensions
            for token in re.findall(r"\w+", text.casefold()):
                digest = hashlib.sha256(token.encode()).digest()
                vector[int.from_bytes(digest[:8], "big") % self.dimensions] += 1.0 if digest[8] & 1 else -1.0
            norm = math.sqrt(sum(x * x for x in vector))
            result.append([x / norm for x in vector] if norm else vector)
        return result

    def embed_query(self, text: str) -> list[float]:
        return self.embed_texts([text])[0]


class OpenAIEmbeddingProvider:
    is_local = False
    def __init__(self, model_name: str = "text-embedding-3-small", dimensions: int = 1536, **client_options):
        self.model_name, self.dimensions, self.client_options = model_name, dimensions, client_options

    def embed_texts(self, texts: Sequence[str]) -> list[list[float]]:
        try:
            from openai import OpenAI
        except ImportError as exc:
            raise ImportError("Install the optional openai package to use OpenAI embeddings") from exc
        if not texts:
            return []
        response = OpenAI(**self.client_options).embeddings.create(model=self.model_name, input=list(texts), dimensions=self.dimensions)
        return [list(item.embedding) for item in sorted(response.data, key=lambda item: item.index)]

    def embed_query(self, text: str) -> list[float]:
        return self.embed_texts([text])[0]


class LocalEmbeddingProvider:
    is_local = True
    def __init__(self, model_name: str, dimensions: int):
        self.model_name, self.dimensions = model_name, dimensions
        self._model = None

    def embed_texts(self, texts: Sequence[str]) -> list[list[float]]:
        if self._model is None:
            try:
                from sentence_transformers import SentenceTransformer
            except ImportError as exc:
                raise ImportError("Install sentence-transformers to use local model embeddings") from exc
            self._model = SentenceTransformer(self.model_name)
        return [list(map(float, vector)) for vector in self._model.encode(list(texts))]

    def embed_query(self, text: str) -> list[float]:
        return self.embed_texts([text])[0]
