"""
Benchmark Suite — predefined neurosymbolic benchmarks.

Includes standard benchmarks for testing reasoning,
pattern recognition, and memory capabilities.
"""

from __future__ import annotations

from typing import Any, Callable

from neurosymbol.experiment.runner import ExperimentRunner, ExperimentConfig
from neurosymbol.bridge.hybrid import HybridReasoner
from neurosymbol.memory.knowledge import KnowledgeGraph, Entity, Relation
import numpy as np
from neurosymbol.neural.encoder import ConceptEncoder


class BenchmarkSuite:
    """Predefined benchmarks for neurosymbolic systems."""

    def __init__(self):
        self.runner = ExperimentRunner()
        self._register_benchmarks()

    def run_all(self) -> Any:
        configs = [
            ExperimentConfig("transitivity", "Transitive reasoning via symbolic rules"),
            ExperimentConfig("analogy", "Neural analogy solving"),
            ExperimentConfig("pattern_discovery", "Clustering and pattern abstraction"),
            ExperimentConfig(
                "knowledge_graph_traversal", "Graph-based knowledge retrieval"
            ),
            ExperimentConfig(
                "reasoning_under_uncertainty", "Hybrid reasoning with partial evidence"
            ),
            ExperimentConfig("memory_retrieval", "Episodic memory recall accuracy"),
            ExperimentConfig(
                "compositional_grounding", "Symbol composition to vector space"
            ),
        ]
        return self.runner.run_all(configs)

    def run_single(self, name: str) -> Any:
        config = ExperimentConfig(name, name)
        return self.runner.run(config)

    def report(self) -> Any:
        return self.runner.compare()

    def _register_benchmarks(self) -> None:
        self.runner.register("transitivity", self._bench_transitivity)
        self.runner.register("analogy", self._bench_analogy)
        self.runner.register("pattern_discovery", self._bench_patterns)
        self.runner.register("knowledge_graph_traversal", self._bench_kg)
        self.runner.register("reasoning_under_uncertainty", self._bench_uncertainty)
        self.runner.register("memory_retrieval", self._bench_memory)
        self.runner.register("compositional_grounding", self._bench_grounding)

    def _bench_transitivity(self, params: dict) -> dict:
        hr = HybridReasoner()
        hr.add_knowledge(
            facts=["larger(A, B)", "larger(B, C)", "larger(C, D)"],
            rules=["transitivity: larger(X, Y), larger(Y, Z) -> larger(X, Z)"],
        )
        result = hr.reason("larger(A, D)")
        return {
            "proven": result.symbolic_proven,
            "confidence": result.confidence,
            "path": result.path.value,
        }

    def _bench_analogy(self, params: dict) -> dict:
        hr = HybridReasoner()
        hr.add_concept("king", "male ruler")
        hr.add_concept("man", "adult male human")
        hr.add_concept("queen", "female ruler")
        hr.add_concept("woman", "adult female human")
        results = hr.analogy("king", "man", "queen")
        top_match = results[0][0] if results else None
        return {
            "analogy_result": top_match,
            "correct": top_match == "woman",
            "score": results[0][1] if results else 0.0,
        }

    def _bench_patterns(self, params: dict) -> dict:
        hr = HybridReasoner()
        concepts = [
            "parse_json",
            "parse_xml",
            "parse_yaml",
            "parse_csv",
            "write_json",
            "write_xml",
            "write_yaml",
            "write_csv",
            "validate_json",
            "validate_xml",
            "validate_yaml",
            "validate_csv",
        ]
        for c in concepts:
            hr.add_concept(c)
        patterns = hr.discover_patterns()
        return {
            "patterns_found": len(patterns),
            "largest_cluster": patterns[0]["size"] if patterns else 0,
            "clusters": [p["members"] for p in patterns[:3]],
        }

    def _bench_kg(self, params: dict) -> dict:
        kg = KnowledgeGraph()
        kg.add_triple("Alice", "knows", "Bob")
        kg.add_triple("Bob", "knows", "Charlie")
        kg.add_triple("Alice", "works_at", "OpenAI")
        kg.add_triple("Bob", "works_at", "OpenAI")
        path = kg.shortest_path("Alice", "Charlie")
        neighbors = kg.get_neighbors("Bob")
        similar = kg.find_similar("Alice")
        return {
            "path_found": path is not None,
            "path_length": len(path) if path else 0,
            "bob_neighbors": sorted(neighbors),
            "alice_similar": [s[0] for s in similar[:3]],
            "entity_count": kg.entity_count(),
        }

    def _bench_uncertainty(self, params: dict) -> dict:
        hr = HybridReasoner(similarity_threshold=0.3)
        hr.add_knowledge(
            facts=["mammal(dog)", "mammal(cat)", "bird(eagle)"],
            rules=["mammal_inference: mammal(X) -> animal(X)"],
        )
        hr.add_concept("dog", "domesticated canine")
        hr.add_concept("cat", "domesticated feline")
        hr.add_concept("eagle", "bird of prey")
        hr.add_concept("wolf", "wild canine")

        certain = hr.reason("animal(dog)")
        uncertain = hr.reason("animal(wolf)")
        unrelated = hr.reason("animal(rocket)")

        return {
            "certain_query": {
                "proven": certain.symbolic_proven,
                "confidence": certain.confidence,
            },
            "uncertain_query": {
                "proven": uncertain.symbolic_proven,
                "confidence": uncertain.confidence,
            },
            "unrelated_query": {
                "proven": unrelated.symbolic_proven,
                "confidence": unrelated.confidence,
            },
            "certain_gt_uncertain": certain.confidence > uncertain.confidence,
        }

    def _bench_memory(self, params: dict) -> dict:
        from neurosymbol.memory.episodic import EpisodicMemory

        mem = EpisodicMemory()
        mem.store(
            "solved transitivity problem",
            outcome="used forward chaining",
            reward=1.0,
            tags=["reasoning"],
        )
        mem.store(
            "failed analogy test",
            outcome="insufficient concepts",
            reward=-0.5,
            tags=["reasoning"],
        )
        mem.store(
            "pattern cluster found",
            outcome="3 clusters of file parsers",
            reward=0.8,
            tags=["patterns"],
        )
        mem.store(
            "graph traversal fast",
            outcome="BFS completed in 2ms",
            reward=0.9,
            tags=["graph"],
        )

        recent = mem.recall_recent(2)
        by_tag = mem.recall_by_tag("reasoning", top_k=2)
        lesson = mem.lesson_learned("transitivity")
        best = mem.get_best_episodes(1)

        return {
            "total_episodes": mem.stats()["count"],
            "recent_count": len(recent),
            "tagged_count": len(by_tag),
            "lesson_found": bool(lesson),
            "best_reward": best[0].reward if best else 0,
        }

    def _bench_grounding(self, params: dict) -> dict:
        from neurosymbol.bridge.grounding import GroundingEngine

        ge = GroundingEngine()
        v1 = ge.ground("artificial_intelligence")
        v2 = ge.ground("machine_learning")
        sim = ge.find_neural_bridge("artificial_intelligence", "machine_learning")
        composed = ge.compose(["deep", "learning", "neural", "network"])
        decomposed = ge.decompose(composed, ["deep", "learning", "neural", "network"])

        return {
            "ai_ml_similarity": sim,
            "composition_norm": float(np.linalg.norm(composed))
            if composed is not None
            else 0,
            "decomposition_keys": list(decomposed.keys()),
        }
