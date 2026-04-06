"""
Verifiers — symbolic verification checkers for LLM output.

Each verifier checks a specific property of generated content.
If verification fails, the verifier returns a detailed rejection
with the exact error. This is the symbolic layer that catches
neural hallucinations.
"""

from __future__ import annotations

import ast
import json
import re
import subprocess
import tempfile
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable


class Verdict(Enum):
    PASS = "pass"
    FAIL = "fail"
    SKIP = "skip"


@dataclass
class VerificationResult:
    verdict: Verdict
    verifier: str
    message: str = ""
    details: dict[str, Any] = field(default_factory=dict)
    execution_time_ms: float = 0.0

    @property
    def passed(self) -> bool:
        return self.verdict == Verdict.PASS


class Verifier:
    """Base class for all verifiers."""

    name: str = "base"

    def verify(
        self, content: str, context: dict[str, Any] | None = None
    ) -> VerificationResult:
        raise NotImplementedError


class PythonSyntaxVerifier(Verifier):
    """Verify that generated Python code has valid syntax."""

    name = "python_syntax"

    def verify(
        self, content: str, context: dict[str, Any] | None = None
    ) -> VerificationResult:
        import time

        start = time.perf_counter()
        stripped = content.strip()
        if not stripped:
            elapsed = (time.perf_counter() - start) * 1000
            return VerificationResult(
                verdict=Verdict.FAIL,
                verifier=self.name,
                message="Empty Python code",
                execution_time_ms=elapsed,
            )
        try:
            ast.parse(stripped)
            elapsed = (time.perf_counter() - start) * 1000
            return VerificationResult(
                verdict=Verdict.PASS,
                verifier=self.name,
                message="Valid Python syntax",
                details={"lines": stripped.count("\n") + 1},
                execution_time_ms=elapsed,
            )
        except SyntaxError as e:
            elapsed = (time.perf_counter() - start) * 1000
            return VerificationResult(
                verdict=Verdict.FAIL,
                verifier=self.name,
                message=f"Syntax error at line {e.lineno}: {e.msg}",
                details={"lineno": e.lineno, "offset": e.offset, "text": e.text},
                execution_time_ms=elapsed,
            )


class PythonExecutionVerifier(Verifier):
    """Verify that generated Python code executes without errors."""

    name = "python_execution"

    def __init__(self, timeout: float = 10.0):
        self.timeout = timeout

    def verify(
        self, content: str, context: dict[str, Any] | None = None
    ) -> VerificationResult:
        import time

        start = time.perf_counter()
        try:
            result = subprocess.run(
                ["python3", "-c", content],
                capture_output=True,
                text=True,
                timeout=self.timeout,
            )
            elapsed = (time.perf_counter() - start) * 1000

            if result.returncode == 0:
                return VerificationResult(
                    verdict=Verdict.PASS,
                    verifier=self.name,
                    message="Code executed successfully",
                    details={
                        "stdout": result.stdout[:500],
                        "stderr": result.stderr[:200],
                    },
                    execution_time_ms=elapsed,
                )
            else:
                return VerificationResult(
                    verdict=Verdict.FAIL,
                    verifier=self.name,
                    message=f"Execution failed with exit code {result.returncode}",
                    details={
                        "stdout": result.stdout[:500],
                        "stderr": result.stderr[:500],
                        "returncode": result.returncode,
                    },
                    execution_time_ms=elapsed,
                )
        except subprocess.TimeoutExpired:
            elapsed = (time.perf_counter() - start) * 1000
            return VerificationResult(
                verdict=Verdict.FAIL,
                verifier=self.name,
                message=f"Execution timed out after {self.timeout}s",
                execution_time_ms=elapsed,
            )


class PythonTestVerifier(Verifier):
    """Verify that generated Python code passes pytest."""

    name = "python_test"

    def __init__(self, timeout: float = 30.0):
        self.timeout = timeout

    def verify(
        self, content: str, context: dict[str, Any] | None = None
    ) -> VerificationResult:
        import time

        start = time.perf_counter()
        with tempfile.TemporaryDirectory() as tmpdir:
            test_file = f"{tmpdir}/test_generated.py"
            with open(test_file, "w") as f:
                f.write(content)

            try:
                result = subprocess.run(
                    ["python3", "-m", "pytest", test_file, "-v", "--tb=short"],
                    capture_output=True,
                    text=True,
                    timeout=self.timeout,
                )
                elapsed = (time.perf_counter() - start) * 1000

                if result.returncode == 0:
                    passed = re.search(r"(\d+) passed", result.stdout)
                    count = int(passed.group(1)) if passed else 0
                    return VerificationResult(
                        verdict=Verdict.PASS,
                        verifier=self.name,
                        message=f"All tests passed ({count} passed)",
                        details={"stdout": result.stdout[:1000]},
                        execution_time_ms=elapsed,
                    )
                else:
                    return VerificationResult(
                        verdict=Verdict.FAIL,
                        verifier=self.name,
                        message="Some tests failed",
                        details={
                            "stdout": result.stdout[:1000],
                            "stderr": result.stderr[:500],
                        },
                        execution_time_ms=elapsed,
                    )
            except subprocess.TimeoutExpired:
                elapsed = (time.perf_counter() - start) * 1000
                return VerificationResult(
                    verdict=Verdict.FAIL,
                    verifier=self.name,
                    message=f"Tests timed out after {self.timeout}s",
                    execution_time_ms=elapsed,
                )
            except FileNotFoundError:
                elapsed = (time.perf_counter() - start) * 1000
                return VerificationResult(
                    verdict=Verdict.SKIP,
                    verifier=self.name,
                    message="pytest not installed",
                    execution_time_ms=elapsed,
                )


class JSONVerifier(Verifier):
    """Verify that generated output is valid JSON."""

    name = "json_valid"

    def verify(
        self, content: str, context: dict[str, Any] | None = None
    ) -> VerificationResult:
        import time

        start = time.perf_counter()
        try:
            parsed = json.loads(content)
            elapsed = (time.perf_counter() - start) * 1000
            keys = list(parsed.keys()) if isinstance(parsed, dict) else len(parsed)
            return VerificationResult(
                verdict=Verdict.PASS,
                verifier=self.name,
                message="Valid JSON",
                details={"type": type(parsed).__name__, "keys_or_len": keys},
                execution_time_ms=elapsed,
            )
        except json.JSONDecodeError as e:
            elapsed = (time.perf_counter() - start) * 1000
            return VerificationResult(
                verdict=Verdict.FAIL,
                verifier=self.name,
                message=f"Invalid JSON: {e.msg}",
                details={"lineno": e.lineno, "col": e.colno},
                execution_time_ms=elapsed,
            )


class SQLVerifier(Verifier):
    """Verify that generated SQL has valid syntax using sqlite3."""

    name = "sql_syntax"

    def verify(
        self, content: str, context: dict[str, Any] | None = None
    ) -> VerificationResult:
        import sqlite3
        import time

        start = time.perf_counter()
        statements = [s.strip() for s in content.split(";") if s.strip()]
        errors = []

        conn = sqlite3.connect(":memory:")
        try:
            for stmt in statements:
                try:
                    conn.execute(stmt)
                    conn.commit()
                except sqlite3.Error as e:
                    errors.append(f"{stmt[:60]}... -> {e}")
        finally:
            conn.close()

        elapsed = (time.perf_counter() - start) * 1000

        if not errors:
            return VerificationResult(
                verdict=Verdict.PASS,
                verifier=self.name,
                message=f"Valid SQL ({len(statements)} statement(s))",
                details={"statement_count": len(statements)},
                execution_time_ms=elapsed,
            )
        else:
            return VerificationResult(
                verdict=Verdict.FAIL,
                verifier=self.name,
                message=f"{len(errors)} of {len(statements)} statements failed",
                details={"errors": errors[:5]},
                execution_time_ms=elapsed,
            )


class RegexVerifier(Verifier):
    """Verify that generated output matches a required pattern."""

    name = "regex"

    def __init__(self, pattern: str, description: str = ""):
        self.pattern = pattern
        self.description = description or pattern

    def verify(
        self, content: str, context: dict[str, Any] | None = None
    ) -> VerificationResult:
        import time

        start = time.perf_counter()
        match = re.search(self.pattern, content)
        elapsed = (time.perf_counter() - start) * 1000

        if match:
            return VerificationResult(
                verdict=Verdict.PASS,
                verifier=self.name,
                message=f"Matched pattern: {self.description}",
                details={"matched": match.group()[:200]},
                execution_time_ms=elapsed,
            )
        return VerificationResult(
            verdict=Verdict.FAIL,
            verifier=self.name,
            message=f"Did not match required pattern: {self.description}",
            execution_time_ms=elapsed,
        )


class NoEmptyVerifier(Verifier):
    """Verify that output is non-empty and substantive."""

    name = "not_empty"

    def __init__(self, min_length: int = 10):
        self.min_length = min_length

    def verify(
        self, content: str, context: dict[str, Any] | None = None
    ) -> VerificationResult:
        import time

        start = time.perf_counter()
        stripped = content.strip()
        elapsed = (time.perf_counter() - start) * 1000

        if len(stripped) < self.min_length:
            return VerificationResult(
                verdict=Verdict.FAIL,
                verifier=self.name,
                message=f"Output too short: {len(stripped)} chars (min {self.min_length})",
                execution_time_ms=elapsed,
            )
        return VerificationResult(
            verdict=Verdict.PASS,
            verifier=self.name,
            message=f"Output length OK: {len(stripped)} chars",
            execution_time_ms=elapsed,
        )


class CustomVerifier(Verifier):
    """Run an arbitrary verification function."""

    name = "custom"

    def __init__(self, fn: Callable[[str, dict[str, Any] | None], VerificationResult]):
        self._fn = fn

    def verify(
        self, content: str, context: dict[str, Any] | None = None
    ) -> VerificationResult:
        return self._fn(content, context)


def get_verifier(name: str, **kwargs: Any) -> Verifier:
    """Get a verifier by name."""
    verifiers: dict[str, type[Verifier]] = {
        "python_syntax": PythonSyntaxVerifier,
        "python_execution": PythonExecutionVerifier,
        "python_test": PythonTestVerifier,
        "json": JSONVerifier,
        "sql": SQLVerifier,
        "not_empty": NoEmptyVerifier,
    }
    cls = verifiers.get(name)
    if cls is None:
        raise ValueError(
            f"Unknown verifier: {name}. Available: {list(verifiers.keys())}"
        )
    return cls(**kwargs)


def run_verifiers(
    content: str,
    verifiers: list[Verifier],
    context: dict[str, Any] | None = None,
    stop_on_first_fail: bool = False,
) -> list[VerificationResult]:
    """Run a list of verifiers against content."""
    results = []
    for v in verifiers:
        result = v.verify(content, context)
        results.append(result)
        if stop_on_first_fail and not result.passed:
            break
    return results
