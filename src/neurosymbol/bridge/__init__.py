"""
Bridge module — neural-symbolic integration layer.

Connects neural representations to symbolic structures,
enabling the system to reason about learned patterns
and ground symbolic knowledge in perceptual data.
"""

from neurosymbol.bridge.hybrid import HybridReasoner
from neurosymbol.bridge.grounding import GroundingEngine
from neurosymbol.bridge.attention import SymbolicAttention

__all__ = ["HybridReasoner", "GroundingEngine", "SymbolicAttention"]
