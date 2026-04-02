"""
Concept Encoder — neural encoding of symbolic concepts into vector space.

Converts symbols, predicates, and logical structures into
dense vector representations that capture semantic relationships.
Pure numpy implementation with optional torch acceleration.
"""

from __future__ import annotations

import hashlib
import math
import struct
from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass
class EncodingConfig:
    dimension: int = 128
    hash_bits: int = 32
    seed: int = 42
    use_positional: bool = True
    normalize: bool = True


class ConceptEncoder:
    """Encodes symbolic concepts into dense vector representations.

    Uses a deterministic hashing scheme to map symbolic tokens to
    vectors, with compositional operations for combining concepts.
    This enables the neural layer to work with symbolic structures
    without requiring a pre-trained language model.
    """

    def __init__(self, config: EncodingConfig | None = None):
        self.config = config or EncodingConfig()
        self._rng = np.random.RandomState(self.config.seed)
        self._cache: dict[str, np.ndarray] = {}

    @property
    def dimension(self) -> int:
        return self.config.dimension

    def encode_token(self, token: str) -> np.ndarray:
        """Encode a single symbolic token into a vector."""
        if token in self._cache:
            return self._cache[token]

        raw_hash = hashlib.sha256(f"{self.config.seed}:{token}".encode()).digest()

        values = []
        for i in range(0, min(len(raw_hash), 32), 4):
            val = struct.unpack("<f", raw_hash[i : i + 4])[0]
            values.append(val)

        while len(values) < self.config.dimension:
            h = hashlib.sha256(
                f"{self.config.seed}:{token}:{len(values)}".encode()
            ).digest()
            for i in range(0, min(len(h), 32), 4):
                if len(values) >= self.config.dimension:
                    break
                val = struct.unpack("<f", raw_hash[i : i + 4])[0]
                values.append(val)

        vector = np.array(values[: self.config.dimension], dtype=np.float64)

        for _ in range(3):
            rolled = np.roll(vector, shift=7)
            vector = vector * 0.7 + rolled * 0.3

        rng_local = np.random.RandomState(
            int(hashlib.md5(f"{self.config.seed}:{token}".encode()).hexdigest()[:8], 16)
        )
        vector += rng_local.randn(self.config.dimension) * 0.1

        if self.config.normalize:
            norm = np.linalg.norm(vector)
            if norm > 0:
                vector = vector / norm

        self._cache[token] = vector
        return vector

    def encode_composition(
        self, tokens: list[str], mode: str = "additive"
    ) -> np.ndarray:
        """Encode a composition of multiple tokens.

        Args:
            tokens: List of symbolic tokens to compose.
            mode: Composition strategy — "additive", "multiplicative", or "attention".
        """
        if not tokens:
            return np.zeros(self.config.dimension)

        vectors = [self.encode_token(t) for t in tokens]

        if mode == "additive":
            result = np.sum(vectors, axis=0)
        elif mode == "multiplicative":
            result = np.ones(self.config.dimension)
            for v in vectors:
                result *= 0.5 + 0.5 * v
        elif mode == "attention":
            weights = self._compute_attention_weights(vectors)
            result = np.zeros(self.config.dimension)
            for w, v in zip(weights, vectors):
                result += w * v
        elif mode == "positional":
            result = np.zeros(self.config.dimension)
            for i, v in enumerate(vectors):
                positional = self._positional_encoding(i, len(vectors))
                result += v * positional
        else:
            raise ValueError(f"Unknown composition mode: {mode}")

        if self.config.normalize:
            norm = np.linalg.norm(result)
            if norm > 0:
                result = result / norm

        return result

    def encode_relation(self, subject: str, predicate: str, obj: str) -> np.ndarray:
        """Encode a subject-predicate-object triple."""
        s = self.encode_token(subject)
        p = self.encode_token(predicate)
        o = self.encode_token(obj)

        result = s * 0.4 + p * 0.3 + o * 0.3

        if self.config.normalize:
            norm = np.linalg.norm(result)
            if norm > 0:
                result = result / norm

        return result

    def similarity(self, a: np.ndarray, b: np.ndarray, metric: str = "cosine") -> float:
        """Compute similarity between two encoded vectors."""
        if metric == "cosine":
            dot = np.dot(a, b)
            norm_a = np.linalg.norm(a)
            norm_b = np.linalg.norm(b)
            if norm_a == 0 or norm_b == 0:
                return 0.0
            return float(dot / (norm_a * norm_b))
        elif metric == "euclidean":
            return float(-np.linalg.norm(a - b))
        elif metric == "dot":
            return float(np.dot(a, b))
        raise ValueError(f"Unknown metric: {metric}")

    def nearest_concepts(
        self, query: np.ndarray, concepts: dict[str, np.ndarray], top_k: int = 5
    ) -> list[tuple[str, float]]:
        """Find the most similar concepts to a query vector."""
        scores = []
        for name, vec in concepts.items():
            sim = self.similarity(query, vec)
            scores.append((name, sim))
        scores.sort(key=lambda x: x[1], reverse=True)
        return scores[:top_k]

    def _compute_attention_weights(self, vectors: list[np.ndarray]) -> list[float]:
        """Compute self-attention weights over a sequence of vectors."""
        n = len(vectors)
        if n == 1:
            return [1.0]

        matrix = np.zeros((n, n))
        for i in range(n):
            for j in range(n):
                matrix[i][j] = np.dot(vectors[i], vectors[j])

        weights = []
        for i in range(n):
            exp_scores = np.exp(matrix[i] / math.sqrt(self.config.dimension))
            total = np.sum(exp_scores)
            weights.append(float(exp_scores[-1] / total))

        return weights

    def _positional_encoding(self, position: int, total: int) -> np.ndarray:
        """Generate a sinusoidal positional encoding."""
        encoding = np.ones(self.config.dimension)
        for i in range(self.config.dimension):
            freq = 1.0 / (10000 ** (2 * (i // 2) / self.config.dimension))
            if i % 2 == 0:
                encoding[i] = math.sin(position * freq)
            else:
                encoding[i] = math.cos(position * freq)
        return encoding

    def clear_cache(self) -> None:
        self._cache.clear()

    def vocab_size(self) -> int:
        return len(self._cache)
