"""
Experiment Runner — manage and execute neurosymbolic experiments.

Provides a framework for defining, running, and comparing
neurosymbolic experiments with metrics tracking.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Callable

from neurosymbol.experiment.report import ExperimentReport


@dataclass
class ExperimentConfig:
    name: str
    description: str = ""
    parameters: dict[str, Any] = field(default_factory=dict)
    tags: list[str] = field(default_factory=list)


@dataclass
class ExperimentResult:
    experiment_name: str
    success: bool
    duration_ms: float
    metrics: dict[str, float] = field(default_factory=dict)
    output: Any = None
    error: str = ""
    timestamp: float = field(default_factory=time.time)


class ExperimentRunner:
    """Manages and executes neurosymbolic experiments.

    Provides a clean interface for running experiments,
    collecting metrics, and generating comparison reports.
    """

    def __init__(self):
        self._experiments: dict[str, Callable] = {}
        self._results: list[ExperimentResult] = []

    def register(self, name: str, fn: Callable) -> None:
        self._experiments[name] = fn

    def run(self, config: ExperimentConfig) -> ExperimentResult:
        fn = self._experiments.get(config.name)
        if fn is None:
            return ExperimentResult(
                experiment_name=config.name,
                success=False,
                duration_ms=0,
                error=f"Unknown experiment: {config.name}",
            )

        start = time.perf_counter()
        try:
            output = fn(config.parameters)
            duration = (time.perf_counter() - start) * 1000
            metrics = output if isinstance(output, dict) else {"output": output}
            result = ExperimentResult(
                experiment_name=config.name,
                success=True,
                duration_ms=duration,
                metrics=metrics,
                output=output,
            )
        except Exception as e:
            duration = (time.perf_counter() - start) * 1000
            result = ExperimentResult(
                experiment_name=config.name,
                success=False,
                duration_ms=duration,
                error=str(e),
            )

        self._results.append(result)
        return result

    def run_all(self, configs: list[ExperimentConfig]) -> list[ExperimentResult]:
        return [self.run(c) for c in configs]

    def compare(self, names: list[str] | None = None) -> ExperimentReport:
        if names:
            results = [r for r in self._results if r.experiment_name in names]
        else:
            results = list(self._results)
        return ExperimentReport(results)

    def results(self) -> list[ExperimentResult]:
        return list(self._results)

    def clear(self) -> None:
        self._results.clear()
