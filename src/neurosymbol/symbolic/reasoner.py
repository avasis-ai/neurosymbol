"""
Reasoner — forward and backward chaining inference engine.

Provides a high-level interface for logical reasoning over
a knowledge base of facts and rules.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable

from neurosymbol.symbolic.logic import (
    Atom,
    Formula,
    And,
    Or,
    Not,
    Implies,
    parse_formula,
)
from neurosymbol.symbolic.rules import RuleEngine, Rule, RuleTrace
from neurosymbol.symbolic.unification import match_pattern


class InferenceMode(Enum):
    FORWARD = "forward"
    BACKWARD = "backward"
    BOTH = "both"


@dataclass
class InferenceResult:
    """Result of an inference query."""

    proven: bool
    proof_depth: int = 0
    bindings: list[dict[str, Any]] = field(default_factory=list)
    trace: list[RuleTrace] = field(default_factory=list)
    alternative_proofs: int = 0

    def __repr__(self) -> str:
        status = "PROVEN" if self.proven else "UNPROVEN"
        return f"InferenceResult({status}, depth={self.proof_depth}, proofs={self.alternative_proofs + 1})"


class Reasoner:
    """High-level reasoning engine combining forward and backward chaining.

    Provides a clean API for querying knowledge bases, adding rules,
    and tracing inference paths.
    """

    def __init__(self, mode: InferenceMode = InferenceMode.BOTH):
        self.mode = mode
        self.engine = RuleEngine()
        self._query_hooks: list[Callable] = []

    def add_fact(self, fact: str | Atom) -> None:
        self.engine.add_fact(fact)

    def add_facts(self, facts: list[str]) -> None:
        self.engine.add_facts(facts)

    def add_rule(
        self, name: str, conditions: list[str], conclusion: str, priority: int = 0
    ) -> None:
        parsed_conditions = [self._ensure_formula(c) for c in conditions]
        parsed_conclusion = self._ensure_formula(conclusion)
        rule = Rule(
            name=name,
            conditions=parsed_conditions,
            conclusion=parsed_conclusion,
            priority=priority,
        )
        self.engine.add_rule(rule)

    def add_rules_from_text(self, rules_text: str) -> None:
        """Parse rules from a simple text format.

        Format per line: rule_name: condition1, condition2 -> conclusion
        Example: "transitivity: larger(X, Y), larger(Y, Z) -> larger(X, Z)"
        """
        for line in rules_text.strip().split("\n"):
            line = line.strip()
            if not line or line.startswith("#"):
                continue

            if ":" not in line or "->" not in line:
                continue

            name = line[: line.index(":")].strip()
            body = line[line.index(":") + 1 :].strip()
            parts = body.split("->")
            conditions_str = parts[0].strip()
            conclusion_str = parts[1].strip()

            conditions = [c.strip() for c in conditions_str.split(",") if c.strip()]
            self.add_rule(name, conditions, conclusion_str)

    def query(self, goal: str) -> InferenceResult:
        """Query whether a goal can be proven."""
        for hook in self._query_hooks:
            hook(goal)

        if self.mode in (InferenceMode.FORWARD, InferenceMode.BOTH):
            trace = self.engine.forward_chain()

        if self.mode in (InferenceMode.BACKWARD, InferenceMode.BOTH):
            solutions = self.engine.backward_chain(goal)
            if solutions:
                return InferenceResult(
                    proven=True,
                    proof_depth=1,
                    bindings=solutions,
                    trace=trace if self.mode == InferenceMode.BOTH else [],
                    alternative_proofs=len(solutions) - 1,
                )

        target = self._ensure_formula(goal)
        if isinstance(target, Atom) and target in self.engine.facts:
            return InferenceResult(
                proven=True,
                proof_depth=0,
                trace=self.engine.get_trace(),
            )

        return InferenceResult(
            proven=False,
            trace=self.engine.get_trace(),
        )

    def query_all(self, pattern: str) -> list[dict[str, Any]]:
        """Query all facts matching a pattern."""
        return self.engine.query(pattern)

    def explain(self, goal: str) -> str:
        """Generate a human-readable explanation of why a goal was proven."""
        result = self.query(goal)
        if not result.proven:
            return f"Cannot prove: {goal}"

        lines = [f"PROVEN: {goal}", f"Proof depth: {result.proof_depth}"]

        if result.bindings:
            for i, bindings in enumerate(result.bindings):
                lines.append(f"  Solution {i + 1}: {bindings}")

        if result.trace:
            lines.append("Inference trace:")
            for step in result.trace:
                indent = "  " * step.depth
                lines.append(f"  {indent}[{step.rule_name}] -> {step.derived_fact}")

        return "\n".join(lines)

    def on_query(self, hook: Callable) -> Callable:
        self._query_hooks.append(hook)
        return hook

    def get_facts(self) -> list[str]:
        return self.engine.get_facts()

    def get_rules(self) -> list[Rule]:
        return self.engine.get_rules()

    def get_trace(self) -> list[RuleTrace]:
        return self.engine.get_trace()

    def reset(self) -> None:
        self.engine = RuleEngine()

    def _ensure_formula(self, text: str) -> Formula:
        text = text.strip()
        if "&" in text or "|" in text or "~" in text or "->" in text:
            return parse_formula(text)
        if "(" in text:
            name = text[: text.index("(")]
            args_str = text[text.index("(") + 1 : text.rindex(")")]
            args = tuple(a.strip() for a in args_str.split(",") if a.strip())
            return Atom(name, args)
        return Atom(text)
