"""
Experiment Report — formatting and comparison of experiment results.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class ExperimentResult:
    experiment_name: str
    success: bool
    duration_ms: float
    metrics: dict[str, float] = field(default_factory=dict)
    output: Any = None
    error: str = ""


class ExperimentReport:
    """Formats and compares experiment results."""

    def __init__(self, results: list[ExperimentResult]):
        self.results = results

    def summary(self) -> str:
        if not self.results:
            return "No results."

        lines = ["=" * 60, "EXPERIMENT REPORT", "=" * 60, ""]

        successful = [r for r in self.results if r.success]
        failed = [r for r in self.results if not r.success]

        lines.append(
            f"Total: {len(self.results)} | Passed: {len(successful)} | Failed: {len(failed)}"
        )
        lines.append("")

        for r in self.results:
            status = "PASS" if r.success else "FAIL"
            lines.append(f"  [{status}] {r.experiment_name} ({r.duration_ms:.1f}ms)")
            if r.success and r.metrics:
                for k, v in r.metrics.items():
                    val = f"{v:.4f}" if isinstance(v, float) else str(v)
                    lines.append(f"         {k}: {val}")
            if not r.success and r.error:
                lines.append(f"         ERROR: {r.error}")
            lines.append("")

        return "\n".join(lines)

    def to_dict(self) -> dict[str, Any]:
        return {
            "total": len(self.results),
            "passed": sum(1 for r in self.results if r.success),
            "failed": sum(1 for r in self.results if not r.success),
            "results": [
                {
                    "name": r.experiment_name,
                    "success": r.success,
                    "duration_ms": r.duration_ms,
                    "metrics": r.metrics,
                    "error": r.error,
                }
                for r in self.results
            ],
        }
