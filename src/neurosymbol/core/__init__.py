"""
Core module — the meta-cognitive agent layer.

Implements self-reflection, goal management, and the
top-level agent that orchestrates all neurosymbolic
components toward AGI-like behavior.
"""

from neurosymbol.core.agent import NeurosymbolicAgent
from neurosymbol.core.metacognition import MetacognitiveMonitor

__all__ = ["NeurosymbolicAgent", "MetacognitiveMonitor"]
