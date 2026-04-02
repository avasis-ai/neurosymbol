"""
Pattern Recognizer — neural pattern detection in encoded data.

Identifies recurring patterns, clusters, and anomalies in
the vector space produced by the ConceptEncoder.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass
class Pattern:
    """A recognized pattern in the vector space."""

    centroid: np.ndarray
    members: list[str] = field(default_factory=list)
    confidence: float = 1.0
    pattern_type: str = "cluster"

    def __repr__(self) -> str:
        return f"Pattern(type={self.pattern_type}, members={len(self.members)}, conf={self.confidence:.2f})"


class PatternRecognizer:
    """Detects patterns in neural-encoded symbolic data.

    Implements clustering, sequence detection, and anomaly
    identification over dense vector representations.
    """

    def __init__(self, min_cluster_size: int = 2, similarity_threshold: float = 0.7):
        self.min_cluster_size = min_cluster_size
        self.similarity_threshold = similarity_threshold
        self._patterns: list[Pattern] = []
        self._sequence_memory: list[np.ndarray] = []
        self._max_sequence_length = 100

    def find_clusters(self, vectors: dict[str, np.ndarray]) -> list[Pattern]:
        """Find clusters of similar concepts using agglomerative clustering."""
        if len(vectors) < 2:
            return []

        names = list(vectors.keys())
        vecs = np.array([vectors[n] for n in names])

        n = len(names)
        assigned = [None] * n

        groups: list[list[int]] = []
        for i in range(n):
            if assigned[i] is not None:
                continue
            group = [i]
            assigned[i] = len(groups)
            for j in range(i + 1, n):
                if assigned[j] is not None:
                    continue
                sim = float(
                    np.dot(vecs[i], vecs[j])
                    / (np.linalg.norm(vecs[i]) * np.linalg.norm(vecs[j]) + 1e-10)
                )
                if sim >= self.similarity_threshold:
                    group.append(j)
                    assigned[j] = len(groups)
            groups.append(group)

        patterns = []
        for group in groups:
            if len(group) < self.min_cluster_size:
                continue
            member_vecs = vecs[group]
            centroid = np.mean(member_vecs, axis=0)
            norm = np.linalg.norm(centroid)
            if norm > 0:
                centroid = centroid / norm
            confidence = float(np.mean([np.dot(vecs[g], centroid) for g in group]))
            patterns.append(
                Pattern(
                    centroid=centroid,
                    members=[names[g] for g in group],
                    confidence=confidence,
                    pattern_type="cluster",
                )
            )

        self._patterns.extend(patterns)
        return patterns

    def detect_sequence_pattern(
        self, sequence: list[np.ndarray]
    ) -> dict[str, Any] | None:
        """Detect recurring subsequences in a vector sequence."""
        if len(sequence) < 4:
            return None

        seq_array = np.array(sequence)
        n = len(seq_array)

        best_pattern = None
        best_score = 0.0

        for pattern_len in range(2, n // 2 + 1):
            pattern = seq_array[:pattern_len]
            scores = []
            for i in range(pattern_len, n - pattern_len + 1):
                candidate = seq_array[i : i + pattern_len]
                sim = float(
                    np.mean(
                        [
                            np.dot(pattern[j], candidate[j])
                            / (
                                np.linalg.norm(pattern[j])
                                * np.linalg.norm(candidate[j])
                                + 1e-10
                            )
                            for j in range(pattern_len)
                        ]
                    )
                )
                scores.append(sim)

            if scores:
                avg_score = float(np.mean(scores))
                max_score = float(np.max(scores))
                combined = avg_score * 0.7 + max_score * 0.3
                if combined > best_score and combined > self.similarity_threshold:
                    best_score = combined
                    best_pattern = {
                        "length": pattern_len,
                        "avg_similarity": avg_score,
                        "max_similarity": max_score,
                        "combined_score": combined,
                        "occurrences": int(
                            np.sum(np.array(scores) > self.similarity_threshold)
                        ),
                    }

        return best_pattern

    def detect_anomaly(
        self, vector: np.ndarray, reference_vectors: list[np.ndarray]
    ) -> tuple[bool, float]:
        """Detect if a vector is anomalous relative to a reference set."""
        if not reference_vectors:
            return False, 0.0

        ref_array = np.array(reference_vectors)
        mean_vec = np.mean(ref_array, axis=0)
        std_vec = np.std(ref_array, axis=0) + 1e-10

        z_scores = np.abs(vector - mean_vec) / std_vec
        max_z = float(np.max(z_scores))
        avg_z = float(np.mean(z_scores))
        anomaly_score = max_z * 0.6 + avg_z * 0.4

        is_anomaly = anomaly_score > 2.0
        return is_anomaly, anomaly_score

    def abstract_pattern(self, pattern: Pattern) -> str:
        """Generate a symbolic abstraction of a neural pattern.

        Takes the common prefix/suffix of member names to
        create a generalized symbolic representation.
        """
        if not pattern.members:
            return "empty_pattern"

        names = pattern.members

        def common_prefix(strs: list[str]) -> str:
            if not strs:
                return ""
            prefix = strs[0]
            for s in strs[1:]:
                while not s.startswith(prefix):
                    prefix = prefix[:-1]
            return prefix

        def common_suffix(strs: list[str]) -> str:
            if not strs:
                return ""
            suffix = strs[0]
            for s in strs[1:]:
                while not s.endswith(suffix):
                    suffix = suffix[1:]
            return suffix

        prefix = common_prefix(names)
        suffix = common_suffix(names)

        parts = []
        if prefix:
            parts.append(prefix.rstrip("-_"))
        parts.append("*")
        if suffix:
            parts.append(suffix.lstrip("-_"))

        return "_".join(parts)

    def get_patterns(self) -> list[Pattern]:
        return list(self._patterns)

    def reset(self) -> None:
        self._patterns.clear()
        self._sequence_memory.clear()
