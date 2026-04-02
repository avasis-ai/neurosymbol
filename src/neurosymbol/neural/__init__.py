"""
Neural module — pattern recognition, encoding, and embedding.

Provides the neural substrate for the neurosymbolic framework.
Uses pure numpy for zero-dependency inference, with optional
torch backend for GPU acceleration.
"""

from neurosymbol.neural.encoder import ConceptEncoder
from neurosymbol.neural.pattern import PatternRecognizer
from neurosymbol.neural.embedding import EmbeddingSpace

__all__ = ["ConceptEncoder", "PatternRecognizer", "EmbeddingSpace"]
