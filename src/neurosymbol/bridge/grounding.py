"""
Grounding Engine — grounds neural representations in symbolic knowledge.

Maps between the continuous vector space and discrete symbolic
structures, enabling bidirectional reasoning.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from neurosymbol.neural.encoder import ConceptEncoder
from neurosymbol.symbolic.logic import Atom
from neurosymbol.neural.embedding import EmbeddingSpace


class GroundingEngine:
    """Grounds neural representations in symbolic structures.

    Provides bidirectional mapping:
    - Symbol -> Vector (grounding)
    - Vector -> Symbol (recognition)
    - Symbol composition -> Vector (compositional grounding)
    """

    def __init__(self, encoder: ConceptEncoder | None = None):
        self.encoder = encoder or ConceptEncoder()
        self.space = EmbeddingSpace(dimension=self.encoder.dimension)
        self._grounding_map: dict[str, list[str]] = {}

    def ground(self, symbol: str) -> np.ndarray:
        """Ground a symbol to its vector representation."""
        vec = self.space.get(symbol)
        if vec is not None:
            return vec
        vec = self.encoder.encode_token(symbol)
        self.space.add(symbol, vec)
        return vec

    def recognize(self, vector: np.ndarray, top_k: int = 3) -> list[tuple[str, float]]:
        """Recognize which symbols a vector corresponds to."""
        return self.space.search(vector, top_k=top_k)

    def ground_relation(self, subject: str, predicate: str, obj: str) -> np.ndarray:
        """Ground a symbolic relation triple into vector space."""
        s = self.ground(subject)
        p = self.ground(predicate)
        o = self.ground(obj)
        return self.encoder.encode_relation(subject, predicate, obj)

    def link_symbols(self, neural_id: str, symbols: list[str]) -> None:
        """Link a neural concept to one or more symbolic representations."""
        self._grounding_map[neural_id] = symbols

    def get_symbolic_links(self, neural_id: str) -> list[str]:
        return self._grounding_map.get(neural_id, [])

    def find_neural_bridge(self, sym1: str, sym2: str) -> float:
        """Find the neural similarity between two symbolic concepts."""
        v1 = self.ground(sym1)
        v2 = self.ground(sym2)
        return self.encoder.similarity(v1, v2)

    def cluster_concepts(
        self, symbols: list[str], threshold: float = 0.7
    ) -> dict[str, list[str]]:
        """Cluster symbols based on their neural similarity."""
        for s in symbols:
            self.ground(s)
        return self.space.cluster(threshold=threshold)

    def compose(self, symbols: list[str], mode: str = "additive") -> np.ndarray:
        """Compose multiple symbols into a single grounded vector."""
        vec = self.encoder.encode_composition(symbols, mode=mode)
        return vec

    def decompose(self, vector: np.ndarray, components: list[str]) -> dict[str, float]:
        """Decompose a vector into contributions from known components."""
        total_vec = vector
        contributions = {}
        component_vecs = [(s, self.ground(s)) for s in components]

        if not component_vecs:
            return contributions

        similarity_matrix = np.array(
            [self.encoder.similarity(total_vec, cv) for _, cv in component_vecs]
        )

        total = np.sum(similarity_matrix) + 1e-10
        for i, (name, _) in enumerate(component_vecs):
            contributions[name] = float(similarity_matrix[i] / total)

        return contributions
