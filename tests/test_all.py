import numpy as np
import pytest

from neurosymbol.neural.encoder import ConceptEncoder, EncodingConfig
from neurosymbol.neural.pattern import PatternRecognizer
from neurosymbol.neural.embedding import EmbeddingSpace
from neurosymbol.symbolic.logic import Atom, Not, And, Or, Implies, parse_formula
from neurosymbol.symbolic.rules import RuleEngine, Rule
from neurosymbol.symbolic.unification import (
    unify,
    match_pattern,
    is_variable,
    occurs_check,
)
from neurosymbol.symbolic.reasoner import Reasoner, InferenceMode
from neurosymbol.bridge.hybrid import HybridReasoner
from neurosymbol.bridge.grounding import GroundingEngine
from neurosymbol.bridge.attention import SymbolicAttention
from neurosymbol.memory.knowledge import KnowledgeGraph, Entity, Relation
from neurosymbol.memory.episodic import EpisodicMemory
from neurosymbol.memory.working import WorkingMemory
from neurosymbol.core.agent import NeurosymbolicAgent, AgentConfig
from neurosymbol.experiment.benchmark import BenchmarkSuite


class TestEncoder:
    def test_encode_token(self):
        enc = ConceptEncoder(EncodingConfig(dimension=64))
        vec = enc.encode_token("hello")
        assert vec.shape == (64,)
        assert abs(np.linalg.norm(vec) - 1.0) < 0.01

    def test_deterministic(self):
        enc = ConceptEncoder(EncodingConfig(dimension=64))
        v1 = enc.encode_token("test")
        v2 = enc.encode_token("test")
        np.testing.assert_array_equal(v1, v2)

    def test_different_tokens_different(self):
        enc = ConceptEncoder(EncodingConfig(dimension=64))
        v1 = enc.encode_token("cat")
        v2 = enc.encode_token("dog")
        assert not np.allclose(v1, v2)

    def test_similarity(self):
        enc = ConceptEncoder(EncodingConfig(dimension=64))
        v = enc.encode_token("test")
        assert abs(enc.similarity(v, v, "cosine") - 1.0) < 0.01

    def test_composition(self):
        enc = ConceptEncoder(EncodingConfig(dimension=64))
        v = enc.encode_composition(["deep", "learning"])
        assert v.shape == (64,)

    def test_cache(self):
        enc = ConceptEncoder(EncodingConfig(dimension=64))
        enc.encode_token("a")
        enc.encode_token("b")
        assert enc.vocab_size() == 2
        enc.clear_cache()
        assert enc.vocab_size() == 0


class TestPatternRecognizer:
    def test_find_clusters(self):
        enc = ConceptEncoder(EncodingConfig(dimension=64, seed=123))
        recognizer = PatternRecognizer(similarity_threshold=0.5, min_cluster_size=2)
        vecs = {}
        for name in [
            "parse_json",
            "parse_xml",
            "parse_yaml",
            "compute_hash",
            "encrypt_aes",
        ]:
            vecs[name] = enc.encode_token(name)
        clusters = recognizer.find_clusters(vecs)
        assert len(clusters) >= 1

    def test_detect_anomaly(self):
        enc = ConceptEncoder(EncodingConfig(dimension=64))
        recognizer = PatternRecognizer()
        normal = [enc.encode_token(f"item_{i}") for i in range(10)]
        anomaly_vec = np.random.randn(64)
        anomaly_vec = anomaly_vec / np.linalg.norm(anomaly_vec)
        is_anom, score = recognizer.detect_anomaly(anomaly_vec, normal)
        assert isinstance(is_anom, bool)
        assert isinstance(score, float)


class TestEmbeddingSpace:
    def test_add_and_search(self):
        space = EmbeddingSpace(dimension=32)
        space.add("hello", np.ones(32))
        results = space.search(np.ones(32), top_k=1)
        assert len(results) == 1
        assert results[0][0] == "hello"
        assert abs(results[0][1] - 1.0) < 0.01

    def test_remove(self):
        space = EmbeddingSpace(dimension=32)
        space.add("test", np.ones(32))
        assert space.remove("test")
        assert not space.remove("nonexistent")

    def test_stats(self):
        space = EmbeddingSpace(dimension=32)
        assert space.stats()["count"] == 0
        space.add("a", np.ones(32))
        assert space.stats()["count"] == 1


class TestLogic:
    def test_atom(self):
        a = Atom("human", ("socrates",))
        assert a.predicate == "human"
        assert a.args == ("socrates",)
        assert "socrates" in str(a)

    def test_negation(self):
        a = Atom("mortal", ("x",))
        n = Not(a)
        assert "mortal" in str(n)

    def test_conjunction(self):
        a = Atom("A", ("x",))
        b = Atom("B", ("x",))
        c = And(a, b)
        assert "&" in str(c)

    def test_operators(self):
        a = Atom("A")
        b = Atom("B")
        c = a & b
        assert isinstance(c, And)
        d = ~a
        assert isinstance(d, Not)
        e = a | b
        assert isinstance(e, Or)
        f = a >> b
        assert isinstance(f, Implies)

    def test_parse_formula(self):
        f = parse_formula("human(socrates) & mortal(X)")
        assert isinstance(f, And)

    def test_variables(self):
        a = Atom("test", ("X", "Y"))
        assert a.variables() == {"X", "Y"}


class TestUnification:
    def test_simple_unify(self):
        result = unify("X", "socrates")
        assert result == {"X": "socrates"}

    def test_unify_fail(self):
        result = unify("a", "b")
        assert result is None

    def test_structural_unify(self):
        result = unify(("f", "X", "a"), ("f", "b", "Y"))
        assert result == {"X": "b", "Y": "a"}

    def test_match_pattern(self):
        result = match_pattern(("likes", "X", "Y"), ("likes", "alice", "bob"))
        assert result == {"X": "alice", "Y": "bob"}

    def test_is_variable(self):
        assert is_variable("X")
        assert not is_variable("Alice")
        assert not is_variable("42")

    def test_occurs_check(self):
        result = unify("X", ("f", "X"))
        assert result is None


class TestRules:
    def test_forward_chain(self):
        engine = RuleEngine()
        engine.add_fact("human(socrates)")
        engine.add_rule(
            Rule(
                name="mortal",
                conditions=[Atom("human", ("X",))],
                conclusion=Atom("mortal", ("X",)),
            )
        )
        trace = engine.forward_chain()
        assert any("mortal" in t.derived_fact for t in trace)

    def test_backward_chain(self):
        engine = RuleEngine()
        engine.add_fact("human(socrates)")
        engine.add_rule(
            Rule(
                name="mortal",
                conditions=[Atom("human", ("X",))],
                conclusion=Atom("mortal", ("X",)),
            )
        )
        solutions = engine.backward_chain("mortal(socrates)")
        assert len(solutions) > 0

    def test_query(self):
        engine = RuleEngine()
        engine.add_fact("likes(alice, bob)")
        engine.add_fact("likes(alice, charlie)")
        results = engine.query("likes(alice, X)")
        assert len(results) == 2


class TestReasoner:
    def test_simple_query(self):
        r = Reasoner()
        r.add_fact("human(socrates)")
        result = r.query("human(socrates)")
        assert result.proven

    def test_rule_query(self):
        r = Reasoner()
        r.add_facts(["human(socrates)"])
        r.add_rule("mortal", ["human(X)"], "mortal(X)")
        result = r.query("mortal(socrates)")
        assert result.proven

    def test_explain(self):
        r = Reasoner()
        r.add_facts(["parent(alice, bob)", "parent(bob, charlie)"])
        r.add_rule("grandparent", ["parent(X, Y)", "parent(Y, Z)"], "grandparent(X, Z)")
        result = r.query("grandparent(alice, charlie)")
        if result.proven:
            explanation = r.explain("grandparent(alice, charlie)")
            assert "PROVEN" in explanation


class TestHybridReasoner:
    def test_basic_reason(self):
        hr = HybridReasoner()
        hr.add_knowledge(
            facts=["human(socrates)"],
            rules=["mortal: human(X) -> mortal(X)"],
        )
        result = hr.reason("mortal(socrates)")
        assert result.confidence > 0

    def test_stats(self):
        hr = HybridReasoner()
        s = hr.stats()
        assert "concepts" in s
        assert "facts" in s


class TestKnowledgeGraph:
    def test_add_and_query(self):
        kg = KnowledgeGraph()
        kg.add_triple("Alice", "knows", "Bob")
        assert kg.entity_count() == 2
        assert kg.relation_count() == 1
        rels = kg.query_relations(subject="Alice")
        assert len(rels) == 1
        assert rels[0].obj == "Bob"

    def test_shortest_path(self):
        kg = KnowledgeGraph()
        kg.add_triple("A", "link", "B")
        kg.add_triple("B", "link", "C")
        path = kg.shortest_path("A", "C")
        assert path == ["A", "B", "C"]

    def test_neighbors(self):
        kg = KnowledgeGraph()
        kg.add_triple("X", "r", "Y")
        kg.add_triple("Z", "r", "X")
        neighbors = kg.get_neighbors("X")
        assert "Y" in neighbors
        assert "Z" in neighbors


class TestEpisodicMemory:
    def test_store_and_recall(self):
        mem = EpisodicMemory()
        mem.store("test episode", reward=0.8, tags=["test"])
        assert mem.stats()["count"] == 1
        recalled = mem.recall("test episode", top_k=1)
        assert len(recalled) == 1

    def test_best_episodes(self):
        mem = EpisodicMemory()
        mem.store("bad", reward=-0.5)
        mem.store("good", reward=0.9)
        best = mem.get_best_episodes(1)
        assert best[0].reward == 0.9


class TestWorkingMemory:
    def test_store_and_retrieve(self):
        wm = WorkingMemory(capacity=3)
        wm.store("key1", "value1")
        assert wm.retrieve("key1") == "value1"
        assert wm.size() == 1

    def test_capacity(self):
        wm = WorkingMemory(capacity=2)
        wm.store("a", 1)
        wm.store("b", 2)
        assert wm.is_full()
        wm.store("c", 3)
        assert wm.size() == 2

    def test_decay(self):
        wm = WorkingMemory(capacity=5, decay_rate=0.5)
        wm.store("a", 1)
        for _ in range(20):
            wm.step()
        assert wm.retrieve("a") is None


class TestAgent:
    def test_basic_agent(self):
        agent = NeurosymbolicAgent(AgentConfig(name="test"))
        agent.learn(
            facts=["human(socrates)", "mortal(X) -> human(X)"],
            rules=["mortal_rule: human(X) -> mortal(X)"],
        )
        result = agent.ask("mortal(socrates)")
        assert result is not None
        assert isinstance(result.answer, (bool, dict, list, type(None)))

    def test_stats(self):
        agent = NeurosymbolicAgent()
        stats = agent.stats()
        assert "encoder" in stats
        assert "reasoner" in stats
        assert "knowledge" in stats


class TestBenchmarkSuite:
    def test_run_all(self):
        suite = BenchmarkSuite()
        results = suite.run_all()
        assert len(results) > 0
        report = suite.report()
        summary = report.summary()
        assert "EXPERIMENT REPORT" in summary
