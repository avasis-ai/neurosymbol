"""
First-order logic representation and operations.

Provides a clean AST for logical formulas with evaluation,
substitution, and normalization capabilities.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


class Formula:
    """Base class for all logical formulas."""

    def __and__(self, other: Formula) -> Formula:
        return And(self, other)

    def __or__(self, other: Formula) -> Formula:
        return Or(self, other)

    def __invert__(self) -> Formula:
        return Not(self)

    def __rshift__(self, other: Formula) -> Formula:
        return Implies(self, other)

    def evaluate(self, bindings: dict[str, Any] | None = None) -> bool:
        raise NotImplementedError

    def substitute(self, var: str, term: Any) -> Formula:
        raise NotImplementedError

    def variables(self) -> set[str]:
        raise NotImplementedError

    def atoms(self) -> list[Atom]:
        raise NotImplementedError

    def to_string(self) -> str:
        raise NotImplementedError

    def __repr__(self) -> str:
        return self.to_string()


@dataclass
class Atom(Formula):
    """A ground or variable atom: predicate(arg1, arg2, ...)."""

    predicate: str
    args: tuple[Any, ...] = ()

    def evaluate(self, bindings: dict[str, Any] | None = None) -> bool:
        return True

    def substitute(self, var: str, term: Any) -> Atom:
        new_args = tuple(
            term if isinstance(a, str) and a == var else a for a in self.args
        )
        return Atom(self.predicate, new_args)

    def variables(self) -> set[str]:
        from neurosymbol.symbolic.unification import is_variable

        return {a for a in self.args if is_variable(a)}

    def atoms(self) -> list[Atom]:
        return [self]

    def to_string(self) -> str:
        if not self.args:
            return self.predicate
        return f"{self.predicate}({', '.join(str(a) for a in self.args)})"

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Atom):
            return NotImplemented
        return self.predicate == other.predicate and self.args == other.args

    def __hash__(self) -> int:
        return hash((self.predicate, self.args))


@dataclass
class Not(Formula):
    """Logical negation."""

    formula: Formula

    def evaluate(self, bindings: dict[str, Any] | None = None) -> bool:
        return not self.formula.evaluate(bindings)

    def substitute(self, var: str, term: Any) -> Not:
        return Not(self.formula.substitute(var, term))

    def variables(self) -> set[str]:
        return self.formula.variables()

    def atoms(self) -> list[Atom]:
        return self.formula.atoms()

    def to_string(self) -> str:
        if isinstance(self.formula, (Atom, Not)):
            return f"~{self.formula.to_string()}"
        return f"~({self.formula.to_string()})"


@dataclass
class And(Formula):
    """Logical conjunction."""

    left: Formula
    right: Formula

    def __repr__(self) -> str:
        return self.to_string()

    def evaluate(self, bindings: dict[str, Any] | None = None) -> bool:
        return self.left.evaluate(bindings) and self.right.evaluate(bindings)

    def substitute(self, var: str, term: Any) -> And:
        return And(self.left.substitute(var, term), self.right.substitute(var, term))

    def variables(self) -> set[str]:
        return self.left.variables() | self.right.variables()

    def atoms(self) -> list[Atom]:
        return self.left.atoms() + self.right.atoms()

    def to_string(self) -> str:
        left_str = (
            self.left.to_string()
            if isinstance(self.left, (Atom, Not))
            else f"({self.left.to_string()})"
        )
        right_str = (
            self.right.to_string()
            if isinstance(self.right, (Atom, Not))
            else f"({self.right.to_string()})"
        )
        return f"{left_str} & {right_str}"


@dataclass
class Or(Formula):
    """Logical disjunction."""

    left: Formula
    right: Formula

    def evaluate(self, bindings: dict[str, Any] | None = None) -> bool:
        return self.left.evaluate(bindings) or self.right.evaluate(bindings)

    def substitute(self, var: str, term: Any) -> Or:
        return Or(self.left.substitute(var, term), self.right.substitute(var, term))

    def variables(self) -> set[str]:
        return self.left.variables() | self.right.variables()

    def atoms(self) -> list[Atom]:
        return self.left.atoms() + self.right.atoms()

    def to_string(self) -> str:
        left_str = (
            self.left.to_string()
            if isinstance(self.left, (Atom, Not))
            else f"({self.left.to_string()})"
        )
        right_str = (
            self.right.to_string()
            if isinstance(self.right, (Atom, Not))
            else f"({self.right.to_string()})"
        )
        return f"{left_str} | {right_str}"


@dataclass
class Implies(Formula):
    """Logical implication: left -> right."""

    left: Formula
    right: Formula

    def evaluate(self, bindings: dict[str, Any] | None = None) -> bool:
        return (not self.left.evaluate(bindings)) or self.right.evaluate(bindings)

    def substitute(self, var: str, term: Any) -> Implies:
        return Implies(
            self.left.substitute(var, term), self.right.substitute(var, term)
        )

    def variables(self) -> set[str]:
        return self.left.variables() | self.right.variables()

    def atoms(self) -> list[Atom]:
        return self.left.atoms() + self.right.atoms()

    def to_string(self) -> str:
        left_str = (
            self.left.to_string()
            if isinstance(self.left, (Atom, Not))
            else f"({self.left.to_string()})"
        )
        right_str = (
            self.right.to_string()
            if isinstance(self.right, (Atom, Not))
            else f"({self.right.to_string()})"
        )
        return f"{left_str} -> {right_str}"


def parse_formula(text: str) -> Formula:
    """Parse a simple logical formula string into a Formula AST.

    Supports: atoms, &, |, ~, ->, parentheses
    Example: "human(socrates) & ~mortal(socrates)"
    """
    text = text.strip()
    tokens = _tokenize(text)
    result, _ = _parse_or(tokens, 0)
    return result


def _tokenize(text: str) -> list[str]:
    tokens = []
    i = 0
    while i < len(text):
        if text[i].isspace():
            i += 1
        elif text[i] in "()~,;&|":
            tokens.append(text[i])
            i += 1
        elif text[i : i + 2] == "->":
            tokens.append("->")
            i += 2
        elif text[i].isalnum() or text[i] in "_":
            j = i
            while j < len(text) and (text[j].isalnum() or text[j] in "_"):
                j += 1
            tokens.append(text[i:j])
            i = j
        else:
            i += 1
    return tokens


def _parse_or(tokens: list[str], pos: int) -> tuple[Formula, int]:
    left, pos = _parse_implies(tokens, pos)
    while pos < len(tokens) and tokens[pos] in ("|", "&"):
        if tokens[pos] == "|":
            pos += 1
            right, pos = _parse_implies(tokens, pos)
            left = Or(left, right)
        elif tokens[pos] == "&":
            pos += 1
            right, pos = _parse_implies(tokens, pos)
            left = And(left, right)
    return left, pos


def _parse_implies(tokens: list[str], pos: int) -> tuple[Formula, int]:
    left, pos = _parse_not(tokens, pos)
    if pos < len(tokens) and tokens[pos] == "->":
        pos += 1
        right, pos = _parse_or(tokens, pos)
        return Implies(left, right), pos
    return left, pos


def _parse_not(tokens: list[str], pos: int) -> tuple[Formula, int]:
    if pos < len(tokens) and tokens[pos] == "~":
        pos += 1
        formula, pos = _parse_not(tokens, pos)
        return Not(formula), pos
    return _parse_atom(tokens, pos)


def _parse_atom(tokens: list[str], pos: int) -> tuple[Formula, int]:
    if pos < len(tokens) and tokens[pos] == "(":
        pos += 1
        formula, pos = _parse_or(tokens, pos)
        if pos < len(tokens) and tokens[pos] == ")":
            pos += 1
        return formula, pos

    if pos >= len(tokens):
        raise ValueError("Unexpected end of formula")

    name = tokens[pos]
    pos += 1

    if pos < len(tokens) and tokens[pos] == "(":
        pos += 1
        args = []
        while pos < len(tokens) and tokens[pos] != ")":
            if tokens[pos] == ",":
                pos += 1
                continue
            args.append(tokens[pos])
            pos += 1
        if pos < len(tokens):
            pos += 1
        return Atom(name, tuple(args)), pos

    return Atom(name), pos
