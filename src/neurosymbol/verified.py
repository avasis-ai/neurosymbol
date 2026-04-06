"""
Verified Generation — neural proposes, symbolic disposes.

The core pipeline that makes neurosymbolic AI useful:
1. Generate output using a local LLM (neural layer)
2. Verify output against symbolic checkers
3. If verification fails, regenerate with error feedback
4. Return verified output or final rejection after max attempts
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

from neurosymbol.llm import LLMClient, LLMConfig, LLMResponse
from neurosymbol.verifiers import (
    Verdict,
    VerificationResult,
    Verifier,
    run_verifiers,
    get_verifier,
)


class GenerationOutcome(Enum):
    VERIFIED = "verified"
    FAILED = "failed"
    SKIPPED = "skipped"


@dataclass
class VerifiedResult:
    outcome: GenerationOutcome
    content: str = ""
    attempts: int = 0
    verifications: list[VerificationResult] = field(default_factory=list)
    generation_time_ms: float = 0.0
    total_time_ms: float = 0.0
    model: str = ""
    error_feedback: list[str] = field(default_factory=list)

    @property
    def verified(self) -> bool:
        return self.outcome == GenerationOutcome.VERIFIED

    def to_dict(self) -> dict[str, Any]:
        return {
            "outcome": self.outcome.value,
            "content": self.content,
            "attempts": self.attempts,
            "generation_time_ms": round(self.generation_time_ms, 1),
            "total_time_ms": round(self.total_time_ms, 1),
            "model": self.model,
            "verifications": [
                {
                    "verifier": v.verifier,
                    "verdict": v.verdict.value,
                    "message": v.message,
                    "time_ms": round(v.execution_time_ms, 1),
                }
                for v in self.verifications
            ],
            "error_feedback": self.error_feedback,
        }


@dataclass
class VerifiedConfig:
    model: str = "gemma4:e4b"
    base_url: str = "http://localhost:11434"
    temperature: float = 0.3
    num_predict: int = 4096
    max_attempts: int = 3
    timeout: float = 120.0
    system_prompt: str = ""
    verifier_names: list[str] = field(default_factory=lambda: ["not_empty"])
    verifier_kwargs: dict[str, dict[str, Any]] = field(default_factory=dict)
    stop_on_first_fail: bool = True


def extract_code(content: str, lang: str = "python") -> str:
    """Extract code block from LLM output."""
    if lang == "python":
        pattern = r"```(?:python|py)?\s*\n(.*?)```"
    elif lang == "sql":
        pattern = r"```(?:sql)?\s*\n(.*?)```"
    elif lang == "json":
        pattern = r"```(?:json)?\s*\n(.*?)```"
    else:
        pattern = r"```\w*\s*\n(.*?)```"

    match = __import__("re").search(pattern, content, __import__("re").DOTALL)
    if match:
        return match.group(1).strip()
    return content.strip()


class VerifiedGenerator:
    """Generate and verify LLM output using symbolic checkers.

    The core neurosymbolic loop:
    - Neural: LLM generates candidate output
    - Symbolic: Verifiers check the output
    - If failed: Error feedback is sent back to the LLM for regeneration
    - Repeat until verified or max attempts reached
    """

    def __init__(self, config: VerifiedConfig | None = None):
        self.config = config or VerifiedConfig()
        self._verifiers: list[Verifier] = []
        self._build_verifiers()

    def _build_verifiers(self) -> None:
        self._verifiers = []
        for name in self.config.verifier_names:
            kwargs = self.config.verifier_kwargs.get(name, {})
            self._verifiers.append(get_verifier(name, **kwargs))

    def set_verifiers(self, verifiers: list[Verifier]) -> None:
        self._verifiers = verifiers

    def generate(
        self,
        prompt: str,
        system: str | None = None,
        extract: str | None = None,
    ) -> VerifiedResult:
        """Generate verified output.

        Args:
            prompt: The generation prompt.
            system: Optional system prompt override.
            extract: If set, extract code blocks of this language before verifying.
                     One of "python", "sql", "json", or None.

        Returns:
            VerifiedResult with the verified content or failure details.
        """
        total_start = time.perf_counter()
        all_verifications: list[VerificationResult] = []
        error_feedback: list[str] = []
        last_content = ""

        llm_config = LLMConfig(
            base_url=self.config.base_url,
            model=self.config.model,
            temperature=self.config.temperature,
            num_predict=self.config.num_predict,
            timeout=self.config.timeout,
            system_prompt=system or self.config.system_prompt,
        )

        for attempt in range(1, self.config.max_attempts + 1):
            attempt_prompt = prompt
            if error_feedback:
                attempt_prompt = (
                    f"{prompt}\n\n"
                    f"IMPORTANT: Your previous attempt failed verification:\n"
                    + "\n".join(f"- {e}" for e in error_feedback)
                    + "\n\nFix these issues and try again."
                )

            gen_start = time.perf_counter()
            try:
                with LLMClient(llm_config) as client:
                    response = client.generate(attempt_prompt)
            except Exception as e:
                total_elapsed = (time.perf_counter() - total_start) * 1000
                return VerifiedResult(
                    outcome=GenerationOutcome.FAILED,
                    content="",
                    attempts=attempt,
                    total_time_ms=total_elapsed,
                    model=self.config.model,
                    error_feedback=[f"LLM error: {e}"],
                )

            gen_elapsed = (time.perf_counter() - gen_start) * 1000
            last_content = response.content

            content_to_verify = (
                extract_code(response.content, extract) if extract else response.content
            )

            results = run_verifiers(
                content_to_verify,
                self._verifiers,
                stop_on_first_fail=self.config.stop_on_first_fail,
            )
            all_verifications.extend(results)

            failures = [r for r in results if not r.passed]
            if not failures:
                total_elapsed = (time.perf_counter() - total_start) * 1000
                return VerifiedResult(
                    outcome=GenerationOutcome.VERIFIED,
                    content=content_to_verify,
                    attempts=attempt,
                    verifications=all_verifications,
                    generation_time_ms=gen_elapsed,
                    total_time_ms=total_elapsed,
                    model=response.model,
                    error_feedback=error_feedback,
                )

            error_feedback = [f.message for f in failures]

        total_elapsed = (time.perf_counter() - total_start) * 1000
        return VerifiedResult(
            outcome=GenerationOutcome.FAILED,
            content=last_content,
            attempts=self.config.max_attempts,
            verifications=all_verifications,
            total_time_ms=total_elapsed,
            model=self.config.model,
            error_feedback=error_feedback,
        )

    def generate_python(
        self,
        prompt: str,
        run_tests: bool = False,
        system: str | None = None,
    ) -> VerifiedResult:
        """Generate and verify Python code.

        Runs syntax verification always, and optionally execution
        and test verification.
        """
        verifiers = [
            get_verifier("python_syntax"),
            get_verifier("not_empty", min_length=5),
        ]
        if run_tests:
            verifiers.append(get_verifier("python_test"))

        original = self._verifiers
        self._verifiers = verifiers
        result = self.generate(prompt, system=system, extract="python")
        self._verifiers = original
        return result

    def generate_json(
        self,
        prompt: str,
        system: str | None = None,
    ) -> VerifiedResult:
        """Generate and verify JSON output."""
        original = self._verifiers
        self._verifiers = [
            get_verifier("json"),
            get_verifier("not_empty", min_length=2),
        ]
        result = self.generate(prompt, system=system, extract="json")
        self._verifiers = original
        return result

    def generate_sql(
        self,
        prompt: str,
        system: str | None = None,
    ) -> VerifiedResult:
        """Generate and verify SQL output."""
        original = self._verifiers
        self._verifiers = [get_verifier("sql"), get_verifier("not_empty", min_length=5)]
        result = self.generate(prompt, system=system, extract="sql")
        self._verifiers = original
        return result
