"""
Rule engine — forward and backward chaining with variable unification.

Implements a production rule system that can chain rules together
to derive new facts from existing ones.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

from neurosymbol.symbolic.logic import Atom, Formula, And


@dataclass
class Rule:
    """A production rule: IF conditions THEN conclusion."""

    name: str
    conditions: list[Formula]
    conclusion: Formula
    priority: int = 0
    enabled: bool = True

    def __repr__(self) -> str:
        conds = " & ".join(str(c) for c in self.conditions)
        return f"[{self.name}] {conds} -> {self.conclusion}"


@dataclass
class RuleTrace:
    """Trace of a rule firing."""

    rule_name: str
    bindings: dict[str, Any]
    matched_conditions: list[str]
    derived_fact: str
    depth: int = 0


class RuleEngine:
    """Production rule engine with forward and backward chaining.

    Supports variable unification, rule priorities, and execution
    tracing for debugging and meta-cognitive monitoring.
    """

    def __init__(self, max_depth: int = 50):
        self.rules: list[Rule] = []
        self.facts: set[Atom] = set()
        self.max_depth = max_depth
        self._trace: list[RuleTrace] = []
        self._derived_cache: set[str] = set()

    def add_fact(self, fact: str | Atom) -> None:
        if isinstance(fact, str):
            fact = self._parse_atom(fact)
        self.facts.add(fact)

    def add_facts(self, facts: list[str]) -> None:
        for f in facts:
            self.add_fact(f)

    def remove_fact(self, fact: str | Atom) -> bool:
        if isinstance(fact, str):
            fact = self._parse_atom(fact)
        if fact in self.facts:
            self.facts.discard(fact)
            return True
        return False

    def add_rule(self, rule: Rule) -> None:
        self.rules.append(rule)
        self.rules.sort(key=lambda r: r.priority, reverse=True)

    def has_fact(self, fact_str: str) -> bool:
        target = self._parse_atom(fact_str)
        return target in self.facts

    def query(self, pattern_str: str) -> list[dict[str, Any]]:
        """Query for facts matching a pattern with variables."""
        from neurosymbol.symbolic.unification import match_pattern

        target = self._parse_atom(pattern_str)
        results = []
        for fact in self.facts:
            if not isinstance(fact, Atom) or fact.predicate != target.predicate:
                continue
            bindings = match_pattern(target.args, fact.args)
            if bindings is not None:
                results.append(bindings)
        return results

    def forward_chain(self, max_iterations: int = 100) -> list[RuleTrace]:
        """Run forward chaining until no new facts can be derived."""
        self._trace = []
        iteration = 0
        changed = True

        while changed and iteration < max_iterations:
            changed = False
            iteration += 1

            for rule in self.rules:
                if not rule.enabled:
                    continue

                for bindings in self._match_conditions(rule.conditions):
                    derived = (
                        rule.conclusion.substitute_multiple(bindings)
                        if hasattr(rule.conclusion, "substitute_multiple")
                        else self._substitute_formula(rule.conclusion, bindings)
                    )
                    derived_key = str(derived)

                    if derived_key not in self._derived_cache:
                        if isinstance(derived, Atom):
                            self.facts.add(derived)
                        self._derived_cache.add(derived_key)
                        changed = True

                        self._trace.append(
                            RuleTrace(
                                rule_name=rule.name,
                                bindings=bindings,
                                matched_conditions=[str(c) for c in rule.conditions],
                                derived_fact=derived_key,
                                depth=iteration,
                            )
                        )

        return self._trace

    def backward_chain(self, goal: str, depth: int = 0) -> list[dict[str, Any]]:
        """Prove a goal using backward chaining."""
        if depth > self.max_depth:
            return []

        target = self._parse_atom(goal)

        if target in self.facts:
            return [{}]

        from neurosymbol.symbolic.unification import match_pattern

        all_solutions = []

        for rule in self.rules:
            if not rule.enabled:
                continue

            conclusion = rule.conclusion
            if isinstance(target, Atom) and isinstance(conclusion, Atom):
                if target.predicate != conclusion.predicate:
                    continue
                bindings = match_pattern(conclusion.args, target.args)
            elif isinstance(target, Atom):
                bindings = match_pattern(target, conclusion)
            else:
                bindings = match_pattern(target, conclusion)
            if bindings is None:
                continue

            remaining_conditions = [
                c.substitute(var, val) if hasattr(c, "substitute") else c
                for var, val in bindings.items()
                for c in rule.conditions
            ]

            condition_solutions = [{}]
            for cond in remaining_conditions:
                cond_str = str(cond)
                cond_atom = (
                    self._parse_atom(cond_str) if not isinstance(cond, Atom) else cond
                )

                if cond_atom in self.facts:
                    continue

                sub_solutions = self.backward_chain(cond_str, depth + 1)
                if not sub_solutions:
                    condition_solutions = []
                    break

                new_solutions = []
                for existing in condition_solutions:
                    for sub_sol in sub_solutions:
                        merged = {**existing, **sub_sol}
                        new_solutions.append(merged)
                condition_solutions = new_solutions

            all_solutions.extend(condition_solutions)

        return all_solutions

    def get_trace(self) -> list[RuleTrace]:
        return list(self._trace)

    def reset_derived(self) -> None:
        self._trace.clear()
        self._derived_cache.clear()

    def get_rules(self) -> list[Rule]:
        return list(self.rules)

    def get_facts(self) -> list[str]:
        return sorted(str(f) for f in self.facts)

    def _match_conditions(self, conditions: list[Formula]) -> list[dict[str, Any]]:
        """Match all conditions against current facts, return valid bindings."""
        if not conditions:
            return [{}]

        from neurosymbol.symbolic.unification import match_pattern

        first = conditions[0]
        rest = conditions[1:]

        if isinstance(first, Atom):
            solutions = []
            for fact in self.facts:
                if not isinstance(fact, Atom) or fact.predicate != first.predicate:
                    continue
                bindings = match_pattern(first.args, fact.args)
                if bindings is not None:
                    solutions.append(bindings)
        else:
            solutions = [{}]

        if not rest:
            return solutions

        results = []
        for bindings in solutions:
            substituted_rest = [self._substitute_formula(c, bindings) for c in rest]
            sub_results = self._match_conditions(substituted_rest)
            for sub in sub_results:
                merged = {**bindings, **sub}
                results.append(merged)

        return results

    def _substitute_formula(
        self, formula: Formula, bindings: dict[str, Any]
    ) -> Formula:
        result = formula
        for var, val in bindings.items():
            if hasattr(result, "substitute"):
                result = result.substitute(var, val)
        return result

    def _parse_atom(self, text: str) -> Atom:
        text = text.strip()
        if "(" in text:
            name = text[: text.index("(")]
            args_str = text[text.index("(") + 1 : text.rindex(")")]
            args = tuple(a.strip() for a in args_str.split(",") if a.strip())
            return Atom(name, args)
        return Atom(text)
