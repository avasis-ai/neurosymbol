"""
Embedding Space — manages vector embeddings and similarity search.

Provides efficient storage and retrieval of concept embeddings
with nearest-neighbor search capabilities.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass
class EmbeddingEntry:
    key: str
    vector: np.ndarray
    metadata: dict[str, Any] = field(default_factory=dict)


class EmbeddingSpace:
    """Manages a vector space of concept embeddings.

    Supports addition, retrieval, and similarity search
    over embedded symbolic concepts.
    """

    def __init__(self, dimension: int = 128):
        self.dimension = dimension
        self._embeddings: dict[str, EmbeddingEntry] = {}

    def add(self, key: str, vector: np.ndarray, metadata: dict | None = None) -> None:
        if vector.shape[0] != self.dimension:
            raise ValueError(
                f"Vector dimension {vector.shape[0]} != space dimension {self.dimension}"
            )
        norm = np.linalg.norm(vector)
        if norm > 0:
            vector = vector / norm
        self._embeddings[key] = EmbeddingEntry(
            key=key, vector=vector, metadata=metadata or {}
        )

    def get(self, key: str) -> np.ndarray | None:
        entry = self._embeddings.get(key)
        return entry.vector if entry else None

    def search(
        self,
        query: np.ndarray,
        top_k: int = 5,
        threshold: float = 0.0,
    ) -> list[tuple[str, float, dict]]:
        """Find nearest neighbors to a query vector."""
        norm = np.linalg.norm(query)
        if norm > 0:
            query = query / norm

        results = []
        for key, entry in self._embeddings.items():
            sim = float(np.dot(query, entry.vector))
            if sim >= threshold:
                results.append((key, sim, entry.metadata))

        results.sort(key=lambda x: x[1], reverse=True)
        return results[:top_k]

    def search_by_key(
        self, query_key: str, top_k: int = 5
    ) -> list[tuple[str, float, dict]]:
        """Find nearest neighbors to an existing embedding."""
        query_vec = self.get(query_key)
        if query_vec is None:
            return []
        return self.search(query_vec, top_k=top_k)

    def analogy(
        self, a: str, b: str, c: str, top_k: int = 3
    ) -> list[tuple[str, float]]:
        """Solve vector analogy: a is to b as c is to ?"""
        va, vb, vc = self.get(a), self.get(b), self.get(c)
        if va is None or vb is None or vc is None:
            return []

        target = vb - va + vc
        return self.search(target, top_k=top_k)

    def cluster(self, threshold: float = 0.7) -> dict[str, list[str]]:
        """Simple agglomerative clustering of embeddings."""
        keys = list(self._embeddings.keys())
        vectors = np.array([self._embeddings[k].vector for k in keys])
        n = len(keys)

        visited = set()
        clusters: dict[str, list[str]] = {}

        for i in range(n):
            if keys[i] in visited:
                continue
            cluster = [keys[i]]
            visited.add(keys[i])
            for j in range(i + 1, n):
                if keys[j] in visited:
                    continue
                sim = float(np.dot(vectors[i], vectors[j]))
                if sim >= threshold:
                    cluster.append(keys[j])
                    visited.add(keys[j])
            clusters[keys[i]] = cluster

        return clusters

    def stats(self) -> dict[str, Any]:
        if not self._embeddings:
            return {"count": 0, "dimension": self.dimension}

        vectors = np.array([e.vector for e in self._embeddings.values()])
        return {
            "count": len(self._embeddings),
            "dimension": self.dimension,
            "avg_norm": float(np.mean(np.linalg.norm(vectors, axis=1))),
            "avg_pairwise_sim": float(
                np.mean(
                    vectors
                    @ vectors.T
                    / (np.linalg.norm(vectors, axis=1, keepdims=True) + 1e-10)
                )
            ),
        }

    def remove(self, key: str) -> bool:
        if key in self._embeddings:
            del self._embeddings[key]
            return True
        return False

    def keys(self) -> list[str]:
        return list(self._embeddings.keys())

    def __len__(self) -> int:
        return len(self._embeddings)

    def __contains__(self, key: str) -> bool:
        return key in self._embeddings
