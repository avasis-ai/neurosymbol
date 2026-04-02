"""
Hybrid Reasoner — the core neural-symbolic integration.

Routes queries between neural similarity search and symbolic
logical inference, combining results for more robust reasoning.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any

import numpy as np

from neurosymbol.neural.encoder import ConceptEncoder, EncodingConfig
from neurosymbol.neural.pattern import PatternRecognizer
from neurosymbol.neural.embedding import EmbeddingSpace
from neurosymbol.symbolic.logic import Atom, Formula
from neurosymbol.symbolic.reasoner import Reasoner, InferenceMode, InferenceResult


class ReasoningPath(Enum):
    NEURAL = "neural"
    SYMBOLIC = "symbolic"
    HYBRID = "hybrid"


@dataclass
class HybridResult:
    """Result from hybrid neural-symbolic reasoning."""

    answer: Any
    confidence: float
    path: ReasoningPath
    neural_score: float = 0.0
    symbolic_proven: bool = False
    explanation: str = ""
    source_nodes: list[str] = field(default_factory=list)

    def __repr__(self) -> str:
        return (
            f"HybridResult(answer={self.answer}, conf={self.confidence:.2f}, "
            f"path={self.path.value})"
        )


class HybridReasoner:
    """Combines neural pattern matching with symbolic logical inference.

    The hybrid approach works as follows:
    1. Encode the query into vector space
    2. Search for similar concepts (neural path)
    3. Attempt symbolic proof (symbolic path)
    4. Combine evidence from both paths
    5. Return result with confidence and explanation
    """

    def __init__(
        self,
        encoder: ConceptEncoder | None = None,
        reasoning_mode: InferenceMode = InferenceMode.BOTH,
        neural_weight: float = 0.4,
        symbolic_weight: float = 0.6,
        similarity_threshold: float = 0.6,
    ):
        self.encoder = encoder or ConceptEncoder()
        self.reasoner = Reasoner(mode=reasoning_mode)
        self.embedding_space = EmbeddingSpace(dimension=self.encoder.dimension)
        self.pattern_recognizer = PatternRecognizer()
        self.neural_weight = neural_weight
        self.symbolic_weight = symbolic_weight
        self.similarity_threshold = similarity_threshold
        self._concept_cache: dict[str, np.ndarray] = {}

    def add_knowledge(self, facts: list[str], rules: list[str] | None = None) -> None:
        """Add symbolic knowledge (facts and optional rules)."""
        self.reasoner.add_facts(facts)
        for fact in facts:
            self._index_concept(fact)
        if rules:
            self.reasoner.add_rules_from_text("\n".join(rules))

    def add_concept(
        self, name: str, description: str = "", metadata: dict | None = None
    ) -> None:
        """Add a concept to the neural embedding space."""
        vector = self.encoder.encode_token(name)
        if description:
            desc_vec = self.encoder.encode_token(description)
            vector = (vector + desc_vec) * 0.5
            norm = np.linalg.norm(vector)
            if norm > 0:
                vector = vector / norm
        self.embedding_space.add(name, vector, metadata)
        self._concept_cache[name] = vector

    def reason(self, query: str) -> HybridResult:
        """Perform hybrid reasoning on a query.

        Combines neural similarity search with symbolic inference
        to produce a result with confidence scoring.
        """
        neural_result = self._neural_path(query)
        symbolic_result = self._symbolic_path(query)

        if (
            symbolic_result.proven
            and neural_result["score"] >= self.similarity_threshold
        ):
            confidence = (
                self.neural_weight * neural_result["score"] + self.symbolic_weight * 1.0
            )
            return HybridResult(
                answer=symbolic_result.bindings if symbolic_result.bindings else True,
                confidence=min(confidence, 1.0),
                path=ReasoningPath.HYBRID,
                neural_score=neural_result["score"],
                symbolic_proven=True,
                explanation=self._generate_explanation(
                    query, neural_result, symbolic_result
                ),
                source_nodes=neural_result["sources"],
            )

        if symbolic_result.proven:
            return HybridResult(
                answer=symbolic_result.bindings if symbolic_result.bindings else True,
                confidence=0.7 + 0.3 * neural_result["score"],
                path=ReasoningPath.SYMBOLIC,
                neural_score=neural_result["score"],
                symbolic_proven=True,
                explanation=self._generate_explanation(
                    query, neural_result, symbolic_result
                ),
                source_nodes=neural_result["sources"],
            )

        if neural_result["score"] >= self.similarity_threshold:
            return HybridResult(
                answer=neural_result["best_match"],
                confidence=neural_result["score"],
                path=ReasoningPath.NEURAL,
                neural_score=neural_result["score"],
                symbolic_proven=False,
                explanation=self._generate_explanation(
                    query, neural_result, symbolic_result
                ),
                source_nodes=neural_result["sources"],
            )

        return HybridResult(
            answer=None,
            confidence=0.0,
            path=ReasoningPath.HYBRID,
            neural_score=neural_result["score"],
            symbolic_proven=False,
            explanation=f"No sufficient evidence for: {query}",
        )

    def analogy(self, a: str, b: str, c: str) -> list[tuple[str, float]]:
        """Solve analogies using neural embeddings.

        Example: "king is to man as queen is to ?" -> woman
        """
        return self.embedding_space.analogy(a, b, c)

    def discover_patterns(self) -> list[dict]:
        """Discover patterns in the knowledge base using neural clustering."""
        if not self._concept_cache:
            return []

        clusters = self.embedding_space.cluster(threshold=self.similarity_threshold)
        patterns = []

        for anchor, members in clusters.items():
            if len(members) < 2:
                continue
            vectors = [
                self._concept_cache[m] for m in members if m in self._concept_cache
            ]
            if not vectors:
                continue
            centroid = np.mean(vectors, axis=0)
            patterns.append(
                {
                    "anchor": anchor,
                    "members": members,
                    "size": len(members),
                    "centroid": centroid.tolist(),
                }
            )

        return sorted(patterns, key=lambda p: p["size"], reverse=True)

    def _neural_path(self, query: str) -> dict[str, Any]:
        query_vec = self.encoder.encode_token(query)
        results = self.embedding_space.search(query_vec, top_k=5)

        if results:
            best_name, best_score, best_meta = results[0]
            return {
                "score": best_score,
                "best_match": best_name,
                "metadata": best_meta,
                "sources": [r[0] for r in results],
            }

        return {"score": 0.0, "best_match": None, "metadata": {}, "sources": []}

    def _symbolic_path(self, query: str) -> InferenceResult:
        return self.reasoner.query(query)

    def _generate_explanation(
        self, query: str, neural: dict, symbolic: InferenceResult
    ) -> str:
        parts = []
        parts.append(f"Query: {query}")

        if neural["score"] > 0:
            parts.append(
                f"Neural similarity: {neural['score']:.2f} "
                f"(nearest: {neural['best_match']})"
            )

        if symbolic.proven:
            parts.append(f"Symbolic proof: depth={symbolic.proof_depth}")
            if symbolic.bindings:
                parts.append(f"Bindings: {symbolic.bindings[0]}")
        else:
            parts.append("Symbolic proof: not found")

        return " | ".join(parts)

    def _index_concept(self, fact_str: str) -> None:
        if fact_str in self._concept_cache:
            return
        vector = self.encoder.encode_token(fact_str)
        self.embedding_space.add(fact_str, vector)
        self._concept_cache[fact_str] = vector

    def stats(self) -> dict[str, Any]:
        return {
            "concepts": len(self._concept_cache),
            "facts": len(self.reasoner.get_facts()),
            "rules": len(self.reasoner.get_rules()),
            "encoder_cache": self.encoder.vocab_size(),
            "embedding_space": self.embedding_space.stats(),
        }
