"""
neurosymbol — Neurosymbolic AGI Experimentation Framework.

Bridges neural pattern recognition with symbolic reasoning
to create systems capable of human-like abstraction, reasoning,
and self-improvement.
"""

__version__ = "0.1.0"

from neurosymbol.core.agent import NeurosymbolicAgent
from neurosymbol.bridge.hybrid import HybridReasoner
from neurosymbol.memory.knowledge import KnowledgeGraph
from neurosymbol.experiment.runner import ExperimentRunner

__all__ = [
    "NeurosymbolicAgent",
    "HybridReasoner",
    "KnowledgeGraph",
    "ExperimentRunner",
]
