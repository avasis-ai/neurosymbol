"""
Unification and pattern matching for symbolic terms.

Implements Robinson's unification algorithm for matching
logical terms with variables.
"""

from __future__ import annotations

from typing import Any


def is_variable(term: Any) -> bool:
    return isinstance(term, str) and len(term) == 1 and term[0].isupper()


def occurs_check(var: str, term: Any, subst: dict[str, Any]) -> bool:
    if term == var:
        return True
    if isinstance(term, str) and term in subst:
        return occurs_check(var, subst[term], subst)
    if isinstance(term, tuple):
        return any(occurs_check(var, t, subst) for t in term)
    return False


def apply_substitution(term: Any, subst: dict[str, Any]) -> Any:
    if isinstance(term, str):
        if term in subst:
            return apply_substitution(subst[term], subst)
        return term
    if isinstance(term, tuple):
        return tuple(apply_substitution(t, subst) for t in term)
    return term


def unify(
    term1: Any, term2: Any, subst: dict[str, Any] | None = None
) -> dict[str, Any] | None:
    """Unify two terms, returning a substitution or None if unification fails.

    Args:
        term1: First term (string, number, or tuple of terms).
        term2: Second term.
        subst: Existing substitution to extend.

    Returns:
        A substitution dict mapping variables to terms, or None.
    """
    if subst is None:
        subst = {}

    term1 = apply_substitution(term1, subst)
    term2 = apply_substitution(term2, subst)

    if term1 == term2:
        return subst

    if is_variable(term1):
        if occurs_check(term1, term2, subst):
            return None
        subst[term1] = term2
        return subst

    if is_variable(term2):
        if occurs_check(term2, term1, subst):
            return None
        subst[term2] = term1
        return subst

    if isinstance(term1, tuple) and isinstance(term2, tuple):
        if len(term1) != len(term2):
            return None
        for t1, t2 in zip(term1, term2):
            subst = unify(t1, t2, subst)
            if subst is None:
                return None
        return subst

    return None


def match_pattern(
    pattern: Any, term: Any, subst: dict[str, Any] | None = None
) -> dict[str, Any] | None:
    """One-way pattern matching: variables only in pattern, not in term.

    Unlike full unification, this only substitutes variables that
    appear in the pattern, never in the term.

    Args:
        pattern: Pattern containing variables (lowercase strings).
        term: Ground term to match against.
        subst: Existing bindings to extend.

    Returns:
        A substitution dict or None if matching fails.
    """
    if subst is None:
        subst = {}

    if is_variable(pattern):
        if pattern in subst:
            return subst if subst[pattern] == term else None
        subst[pattern] = term
        return subst

    if pattern == term:
        return subst

    if isinstance(pattern, tuple) and isinstance(term, tuple):
        if len(pattern) != len(term):
            return None
        for p, t in zip(pattern, term):
            subst = match_pattern(p, t, subst)
            if subst is None:
                return None
        return subst

    return None


def rename_variables(
    term: Any, suffix: str, seen: dict[str, str] | None = None
) -> tuple[Any, dict[str, str]]:
    """Rename all variables in a term to avoid conflicts."""
    if seen is None:
        seen = {}

    if is_variable(term):
        if term in seen:
            return seen[term], seen
        new_name = f"{term}_{suffix}"
        seen[term] = new_name
        return new_name, seen

    if isinstance(term, tuple):
        new_parts = []
        for t in term:
            new_t, seen = rename_variables(t, suffix, seen)
            new_parts.append(new_t)
        return tuple(new_parts), seen

    return term, seen
