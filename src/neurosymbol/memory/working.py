"""
Working Memory — bounded active reasoning buffer.

Maintains a small set of active symbols and facts during
reasoning, with decay and capacity limits.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from neurosymbol.neural.encoder import ConceptEncoder


@dataclass
class MemorySlot:
    key: str
    value: Any
    activation: float = 1.0
    age: int = 0
    priority: int = 0


class WorkingMemory:
    """Bounded working memory with activation-based decay.

    Implements a capacity-limited active memory that maintains
    the most relevant symbols during reasoning. Items decay
    over time unless reinforced.
    """

    def __init__(
        self,
        capacity: int = 7,
        decay_rate: float = 0.1,
        encoder: ConceptEncoder | None = None,
    ):
        self.capacity = capacity
        self.decay_rate = decay_rate
        self.encoder = encoder or ConceptEncoder()
        self._slots: dict[str, MemorySlot] = {}
        self._step_count = 0

    def store(self, key: str, value: Any, priority: int = 0) -> bool:
        """Store an item in working memory. Returns False if at capacity."""
        if key in self._slots:
            self._slots[key].value = value
            self._slots[key].activation = 1.0
            self._slots[key].age = 0
            self._slots[key].priority = max(self._slots[key].priority, priority)
            return True

        if len(self._slots) >= self.capacity:
            self._evict()

        self._slots[key] = MemorySlot(
            key=key, value=value, activation=1.0, age=0, priority=priority
        )
        return True

    def retrieve(self, key: str) -> Any | None:
        slot = self._slots.get(key)
        if slot:
            slot.activation = min(slot.activation + 0.2, 1.0)
            slot.age = 0
            return slot.value
        return None

    def retrieve_all(self) -> dict[str, Any]:
        return {k: s.value for k, s in self._slots.items()}

    def focus(self, query: str, top_k: int = 3) -> list[tuple[str, Any, float]]:
        """Focus on the most relevant items for a query."""
        if not self._slots:
            return []

        query_vec = self.encoder.encode_token(query)
        scored = []

        for key, slot in self._slots.items():
            key_vec = self.encoder.encode_token(key)
            sim = float(np.dot(query_vec, key_vec))
            combined = sim * 0.6 + slot.activation * 0.3 + (slot.priority / 10.0) * 0.1
            scored.append((key, slot.value, combined))

        scored.sort(key=lambda x: x[2], reverse=True)
        for key, _, _ in scored[:top_k]:
            self._slots[key].activation = min(self._slots[key].activation + 0.1, 1.0)

        return scored[:top_k]

    def step(self) -> None:
        """Advance one time step, applying decay."""
        self._step_count += 1
        to_remove = []

        for key, slot in self._slots.items():
            slot.age += 1
            decay = self.decay_rate * (1 + slot.age * 0.1)
            slot.activation = max(slot.activation - decay, 0.0)

            if slot.activation <= 0.0 and slot.priority == 0:
                to_remove.append(key)

        for key in to_remove:
            del self._slots[key]

    def reinforce(self, key: str, amount: float = 0.3) -> bool:
        slot = self._slots.get(key)
        if slot:
            slot.activation = min(slot.activation + amount, 1.0)
            slot.age = 0
            return True
        return False

    def clear(self) -> None:
        self._slots.clear()
        self._step_count = 0

    def contents(self) -> list[dict[str, Any]]:
        return [
            {"key": k, "value": s.value, "activation": s.activation, "age": s.age}
            for k, s in sorted(
                self._slots.items(), key=lambda x: x[1].activation, reverse=True
            )
        ]

    def size(self) -> int:
        return len(self._slots)

    def is_full(self) -> bool:
        return len(self._slots) >= self.capacity

    def _evict(self) -> None:
        if not self._slots:
            return
        weakest = min(
            self._slots.items(), key=lambda x: x[1].activation - x[1].priority * 0.2
        )
        del self._slots[weakest[0]]
