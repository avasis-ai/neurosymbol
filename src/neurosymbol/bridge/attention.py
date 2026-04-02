"""
Symbolic Attention — attention mechanism over symbolic structures.

Applies neural attention-style weighting to symbolic knowledge
graph nodes, enabling soft reasoning over discrete structures.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from neurosymbol.neural.encoder import ConceptEncoder


class SymbolicAttention:
    """Applies attention mechanisms to symbolic structures.

    Computes attention weights over nodes in a knowledge graph
    or facts in a working memory, enabling the system to focus
    on relevant symbolic elements.
    """

    def __init__(self, encoder: ConceptEncoder | None = None):
        self.encoder = encoder or ConceptEncoder()

    def attend(
        self,
        query: str,
        keys: list[str],
        values: list[Any] | None = None,
        temperature: float = 1.0,
    ) -> tuple[list[float], list[Any]]:
        """Compute attention weights over symbolic keys.

        Args:
            query: The query symbol.
            keys: List of key symbols to attend over.
            values: Optional values aligned with keys. Defaults to keys.
            temperature: Softmax temperature (lower = sharper focus).

        Returns:
            Tuple of (attention_weights, selected_values).
        """
        if not keys:
            return [], []

        if values is None:
            values = list(keys)

        query_vec = self.encoder.encode_token(query)
        key_vecs = [self.encoder.encode_token(k) for k in keys]

        scores = np.array([float(np.dot(query_vec, kv)) for kv in key_vecs])

        scaled_scores = scores / (temperature * np.sqrt(self.encoder.dimension) + 1e-10)
        exp_scores = np.exp(scaled_scores - np.max(scaled_scores))
        weights = exp_scores / np.sum(exp_scores)

        return weights.tolist(), values

    def multi_head_attend(
        self,
        query: str,
        keys: list[str],
        values: list[Any] | None = None,
        num_heads: int = 4,
    ) -> tuple[list[float], list[Any]]:
        """Multi-head attention over symbolic keys."""
        if not keys:
            return [], []

        if values is None:
            values = list(keys)

        query_vec = self.encoder.encode_token(query)
        key_vecs = [self.encoder.encode_token(k) for k in keys]
        n = len(keys)
        dim = self.encoder.dimension
        head_dim = dim // num_heads

        combined_weights = np.zeros(n)

        for h in range(num_heads):
            start = h * head_dim
            end = start + head_dim
            q_head = query_vec[start:end]
            k_heads = np.array([kv[start:end] for kv in key_vecs])

            scores = k_heads @ q_head
            scaled = scores / (np.sqrt(head_dim) + 1e-10)
            exp_s = np.exp(scaled - np.max(scaled))
            head_weights = exp_s / np.sum(exp_s)
            combined_weights += head_weights

        combined_weights /= num_heads

        return combined_weights.tolist(), values

    def cross_attention(
        self,
        source_keys: list[str],
        target_keys: list[str],
    ) -> np.ndarray:
        """Compute cross-attention matrix between two sets of symbols.

        Returns an attention matrix where entry (i,j) indicates
        how much source[i] attends to target[j].
        """
        source_vecs = [self.encoder.encode_token(k) for k in source_keys]
        target_vecs = [self.encoder.encode_token(k) for k in target_keys]

        matrix = np.zeros((len(source_vecs), len(target_vecs)))
        for i, sv in enumerate(source_vecs):
            for j, tv in enumerate(target_vecs):
                matrix[i][j] = float(np.dot(sv, tv))

        row_sums = matrix.sum(axis=1, keepdims=True) + 1e-10
        matrix = matrix / row_sums

        return matrix

    def focus(
        self,
        query: str,
        facts: list[str],
        top_k: int = 3,
    ) -> list[tuple[str, float]]:
        """Focus on the most relevant facts for a query."""
        weights, values = self.attend(query, facts)
        scored = list(zip(values, weights))
        scored.sort(key=lambda x: x[1], reverse=True)
        return scored[:top_k]
