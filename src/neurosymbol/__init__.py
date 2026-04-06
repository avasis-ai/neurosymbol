"""
neurosymbol — Neurosymbolic AI: verified generation framework.

Bridges neural LLM generation with symbolic verification.
Every output is checked before delivery. No hallucination survives.
"""

__version__ = "0.2.0"

from neurosymbol.core.agent import NeurosymbolicAgent
from neurosymbol.bridge.hybrid import HybridReasoner
from neurosymbol.memory.knowledge import KnowledgeGraph
from neurosymbol.experiment.runner import ExperimentRunner
from neurosymbol.llm import LLMClient, LLMConfig
from neurosymbol.verified import VerifiedGenerator, VerifiedConfig
from neurosymbol.verifiers import (
    Verifier,
    VerificationResult,
    Verdict,
    PythonSyntaxVerifier,
    PythonExecutionVerifier,
    JSONVerifier,
    SQLVerifier,
    NoEmptyVerifier,
    run_verifiers,
)

__all__ = [
    "NeurosymbolicAgent",
    "HybridReasoner",
    "KnowledgeGraph",
    "ExperimentRunner",
    "LLMClient",
    "LLMConfig",
    "VerifiedGenerator",
    "VerifiedConfig",
    "Verifier",
    "VerificationResult",
    "Verdict",
    "PythonSyntaxVerifier",
    "PythonExecutionVerifier",
    "JSONVerifier",
    "SQLVerifier",
    "NoEmptyVerifier",
    "run_verifiers",
]
