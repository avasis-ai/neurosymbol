"""
Neurosymbolic Agent — the top-level AGI-experimentation agent.

Orchestrates neural encoding, symbolic reasoning, memory,
and metacognition into a unified agent that can learn,
reason, and self-improve.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from neurosymbol.neural.encoder import ConceptEncoder, EncodingConfig
from neurosymbol.neural.pattern import PatternRecognizer
from neurosymbol.neural.embedding import EmbeddingSpace
from neurosymbol.bridge.hybrid import HybridReasoner, HybridResult
from neurosymbol.bridge.grounding import GroundingEngine
from neurosymbol.bridge.attention import SymbolicAttention
from neurosymbol.memory.knowledge import KnowledgeGraph, Entity, Relation
from neurosymbol.memory.episodic import EpisodicMemory
from neurosymbol.memory.working import WorkingMemory
from neurosymbol.core.metacognition import (
    MetacognitiveMonitor,
    CognitiveState,
    CognitiveSnapshot,
)


@dataclass
class AgentConfig:
    name: str = "neurosymbol-agent"
    encoder_dim: int = 128
    working_memory_capacity: int = 7
    reasoning_mode: str = "both"
    neural_weight: float = 0.4
    symbolic_weight: float = 0.6
    similarity_threshold: float = 0.6


class NeurosymbolicAgent:
    """Top-level agent that orchestrates all neurosymbolic components.

    Combines:
    - Neural encoding and pattern recognition
    - Symbolic logic and rule-based reasoning
    - Hybrid neural-symbolic inference
    - Knowledge graph storage
    - Episodic and working memory
    - Metacognitive self-monitoring

    This agent is designed as an experimentation platform for
    neurosymbolic AGI research.
    """

    def __init__(self, config: AgentConfig | None = None):
        self.config = config or AgentConfig()

        from neurosymbol.symbolic.reasoner import InferenceMode

        mode = InferenceMode(self.config.reasoning_mode)

        self.encoder = ConceptEncoder(EncodingConfig(dimension=self.config.encoder_dim))
        self.pattern_recognizer = PatternRecognizer()
        self.embeddings = EmbeddingSpace(dimension=self.config.encoder_dim)
        self.grounding = GroundingEngine(encoder=self.encoder)
        self.attention = SymbolicAttention(encoder=self.encoder)
        self.reasoner = HybridReasoner(
            encoder=self.encoder,
            reasoning_mode=mode,
            neural_weight=self.config.neural_weight,
            symbolic_weight=self.config.symbolic_weight,
            similarity_threshold=self.config.similarity_threshold,
        )
        self.knowledge = KnowledgeGraph(encoder=self.encoder)
        self.episodic = EpisodicMemory(encoder=self.encoder)
        self.working = WorkingMemory(
            capacity=self.config.working_memory_capacity,
            encoder=self.encoder,
        )
        self.monitor = MetacognitiveMonitor(memory=self.episodic)

    def learn(
        self,
        facts: list[str] | None = None,
        rules: list[str] | None = None,
        entities: list[Entity] | None = None,
        relations: list[Relation] | None = None,
    ) -> None:
        """Teach the agent new knowledge."""
        if facts:
            self.reasoner.add_knowledge(facts=facts, rules=rules)
            for f in facts:
                self.working.store(f, f, priority=1)
        if entities:
            for e in entities:
                self.knowledge.add_entity(e)
        if relations:
            for r in relations:
                self.knowledge.add_relation(r)

    def ask(self, query: str) -> HybridResult:
        """Ask the agent a question using hybrid reasoning."""
        self.working.store("current_query", query, priority=5)

        focused = self.attention.focus(
            query, self.working.retrieve_all().keys(), top_k=3
        )
        if focused:
            for key, _ in focused:
                self.working.reinforce(key)

        result = self.reasoner.reason(query)

        snapshot = CognitiveSnapshot(
            state=CognitiveState.REASONING,
            confidence=result.confidence,
            query=query,
            strategy=result.path.value,
        )
        self.monitor.observe(snapshot)

        if result.confidence > 0.5:
            self.monitor.record_success(query, result.confidence)
            self.episodic.store(
                content=query,
                context={"confidence": result.confidence, "path": result.path.value},
                outcome=result.explanation,
                reward=result.confidence,
                tags=["success", result.path.value],
            )
        else:
            self.monitor.record_failure(query, "low_confidence")

        self.working.step()
        return result

    def reflect(self) -> dict[str, Any]:
        """Trigger metacognitive self-reflection."""
        switch, new_strategy = self.monitor.should_switch_strategy()
        insights = self.monitor.get_insights()
        insights["should_switch"] = switch
        insights["suggested_strategy"] = new_strategy

        if switch and new_strategy:
            self.episodic.store(
                content=f"Strategy switch to {new_strategy}",
                outcome="Metacognitive intervention",
                reward=0.1,
                tags=["metacognition", "strategy_switch"],
            )

        return insights

    def discover_patterns(self) -> list[dict]:
        """Discover patterns in the current knowledge base."""
        return self.reasoner.discover_patterns()

    def recall_experience(self, query: str, top_k: int = 3) -> list[dict]:
        """Recall similar past experiences."""
        episodes = self.episodic.recall(query, top_k=top_k)
        return [
            {
                "id": ep.episode_id,
                "content": ep.content,
                "outcome": ep.outcome,
                "reward": ep.reward,
                "tags": ep.tags,
            }
            for ep in episodes
        ]

    def analogy(self, a: str, b: str, c: str) -> list[tuple[str, float]]:
        """Solve analogies: a is to b as c is to ?"""
        return self.reasoner.analogy(a, b, c)

    def stats(self) -> dict[str, Any]:
        return {
            "config": {
                "name": self.config.name,
                "encoder_dim": self.config.encoder_dim,
                "wm_capacity": self.config.working_memory_capacity,
            },
            "encoder": {"vocab_size": self.encoder.vocab_size()},
            "reasoner": self.reasoner.stats(),
            "knowledge": self.knowledge.stats(),
            "episodic": self.episodic.stats(),
            "working": {"size": self.working.size(), "capacity": self.working.capacity},
            "metacognition": self.monitor.get_insights(),
        }
