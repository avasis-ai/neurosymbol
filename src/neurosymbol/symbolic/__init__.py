"""
Symbolic module — logic, rules, and structured reasoning.

Implements first-order logic, rule engines, and pattern
matching that form the symbolic backbone of the framework.
"""

from neurosymbol.symbolic.logic import Atom, Not, And, Or, Implies, Formula
from neurosymbol.symbolic.rules import RuleEngine, Rule
from neurosymbol.symbolic.unification import unify, match_pattern
from neurosymbol.symbolic.reasoner import Reasoner, InferenceMode

__all__ = [
    "Atom",
    "Not",
    "And",
    "Or",
    "Implies",
    "Formula",
    "RuleEngine",
    "Rule",
    "unify",
    "match_pattern",
    "Reasoner",
    "InferenceMode",
]
