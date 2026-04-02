"""
Metacognitive Monitor — self-reflection and performance tracking.

Monitors the agent's own reasoning processes, identifies failures,
and triggers strategy adjustments for self-improvement.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any

from neurosymbol.memory.episodic import EpisodicMemory


class CognitiveState(Enum):
    EXPLORING = "exploring"
    REASONING = "reasoning"
    STUCK = "stuck"
    CONFIDENT = "confident"
    UNCERTAIN = "uncertain"
    LEARNING = "learning"


@dataclass
class CognitiveSnapshot:
    state: CognitiveState
    confidence: float
    query: str = ""
    strategy: str = ""
    knowledge_utilization: float = 0.0
    error_rate: float = 0.0


class MetacognitiveMonitor:
    """Monitors and reflects on the agent's own cognitive processes.

    Tracks reasoning performance, identifies patterns in failures,
    and suggests strategy adjustments for self-improvement.
    """

    def __init__(self, memory: EpisodicMemory | None = None):
        self.memory = memory or EpisodicMemory()
        self._history: list[CognitiveSnapshot] = []
        self._confidence_window: list[float] = []
        self._window_size = 20
        self._failure_patterns: dict[str, int] = {}
        self._strategy_history: dict[str, list[float]] = {}

    def observe(self, snapshot: CognitiveSnapshot) -> None:
        self._history.append(snapshot)
        self._confidence_window.append(snapshot.confidence)
        if len(self._confidence_window) > self._window_size:
            self._confidence_window.pop(0)

        if snapshot.strategy:
            if snapshot.strategy not in self._strategy_history:
                self._strategy_history[snapshot.strategy] = []
            self._strategy_history[snapshot.strategy].append(snapshot.confidence)

    def current_state(self) -> CognitiveState:
        if len(self._confidence_window) < 3:
            return CognitiveState.EXPLORING

        recent = self._confidence_window[-5:]
        avg_confidence = sum(recent) / len(recent)
        trend = recent[-1] - recent[0]

        if avg_confidence > 0.8:
            return CognitiveState.CONFIDENT
        elif avg_confidence < 0.3 and trend < -0.1:
            return CognitiveState.STUCK
        elif avg_confidence < 0.5:
            return CognitiveState.UNCERTAIN
        elif trend > 0.1:
            return CognitiveState.LEARNING
        else:
            return CognitiveState.REASONING

    def should_switch_strategy(self) -> tuple[bool, str]:
        state = self.current_state()
        if state == CognitiveState.STUCK:
            best_strategy = self._best_strategy()
            return True, best_strategy
        if state == CognitiveState.UNCERTAIN and len(self._history) > 10:
            best_strategy = self._best_strategy()
            current = self._history[-1].strategy
            if best_strategy and best_strategy != current:
                return True, best_strategy
        return False, ""

    def suggest_improvement(self) -> str:
        state = self.current_state()
        if state == CognitiveState.STUCK:
            return "Consider switching reasoning strategy or expanding knowledge base."
        if state == CognitiveState.UNCERTAIN:
            return "Add more relevant facts or concepts to improve confidence."
        if state == CognitiveState.LEARNING:
            return "Current trajectory is improving. Continue current approach."
        if state == CognitiveState.CONFIDENT:
            return "High confidence. Consider tackling harder queries."
        return "Continue exploring the knowledge space."

    def record_failure(self, query: str, error_type: str) -> None:
        self._failure_patterns[error_type] = (
            self._failure_patterns.get(error_type, 0) + 1
        )
        self.memory.store(
            content=f"FAILED: {query}",
            context={"error_type": error_type},
            outcome=f"Failed due to: {error_type}",
            reward=-0.5,
            tags=["failure", error_type],
        )

    def record_success(self, query: str, confidence: float) -> None:
        self.memory.store(
            content=f"SUCCESS: {query}",
            context={"confidence": confidence},
            outcome=f"Solved with confidence {confidence:.2f}",
            reward=confidence,
            tags=["success"],
        )

    def get_insights(self) -> dict[str, Any]:
        return {
            "current_state": self.current_state().value,
            "avg_confidence": sum(self._confidence_window)
            / max(len(self._confidence_window), 1),
            "total_observations": len(self._history),
            "top_failures": sorted(
                self._failure_patterns.items(), key=lambda x: x[1], reverse=True
            )[:5],
            "best_strategy": self._best_strategy(),
            "suggestion": self.suggest_improvement(),
            "memory_stats": self.memory.stats(),
        }

    def _best_strategy(self) -> str:
        if not self._strategy_history:
            return ""
        best_name = ""
        best_avg = 0.0
        for name, confidences in self._strategy_history.items():
            if len(confidences) >= 2:
                avg = sum(confidences[-5:]) / len(confidences[-5:])
                if avg > best_avg:
                    best_avg = avg
                    best_name = name
        return best_name
