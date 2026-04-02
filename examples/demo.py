from neurosymbol import NeurosymbolicAgent, AgentConfig, HybridReasoner, KnowledgeGraph
from neurosymbol.memory.knowledge import Entity, Relation
from neurosymbol.symbolic.logic import Atom, And, Or, Not, Implies, parse_formula
from neurosymbol.neural.encoder import ConceptEncoder
from neurosymbol.bridge.attention import SymbolicAttention


def demo_basic_reasoning():
    print("=" * 60)
    print("DEMO 1: Basic Neurosymbolic Reasoning")
    print("=" * 60)

    agent = NeurosymbolicAgent(AgentConfig(name="philosophy-bot"))

    agent.learn(
        facts=[
            "human(socrates)",
            "human(plato)",
            "human(aristotle)",
            "greek(socrates)",
            "greek(plato)",
            "greek(aristotle)",
        ],
        rules=[
            "mortal: human(X) -> mortal(X)",
            "greek_human: greek(X), human(X) -> greek_philosopher(X)",
        ],
    )

    queries = ["mortal(socrates)", "greek_philosopher(plato)", "mortal(aristotle)"]
    for q in queries:
        result = agent.ask(q)
        print(f"\n  Query: {q}")
        print(f"  Answer: {result.answer}")
        print(f"  Confidence: {result.confidence:.3f}")
        print(f"  Path: {result.path.value}")


def demo_knowledge_graph():
    print("\n" + "=" * 60)
    print("DEMO 2: Knowledge Graph with Neural Search")
    print("=" * 60)

    kg = KnowledgeGraph()
    kg.add_triple("Python", "is_a", "programming_language")
    kg.add_triple("Python", "used_for", "machine_learning")
    kg.add_triple("machine_learning", "subset_of", "artificial_intelligence")
    kg.add_triple("PyTorch", "used_for", "deep_learning")
    kg.add_triple("deep_learning", "subset_of", "machine_learning")

    path = kg.shortest_path("Python", "artificial_intelligence")
    print(f"\n  Path from Python to AI: {path}")

    similar = kg.find_similar("machine_learning")
    print(f"  Similar to 'machine_learning': {[s[0] for s in similar]}")

    print(f"  Stats: {kg.stats()}")


def demo_analogy():
    print("\n" + "=" * 60)
    print("DEMO 3: Neural Analogy Solving")
    print("=" * 60)

    agent = NeurosymbolicAgent()
    agent.learn(
        facts=[],
        entities=[
            Entity("king", "person", {"gender": "male", "role": "ruler"}),
            Entity("queen", "person", {"gender": "female", "role": "ruler"}),
            Entity("man", "person", {"gender": "male"}),
            Entity("woman", "person", {"gender": "female"}),
        ],
    )

    result = agent.analogy("king", "man", "queen")
    print(f"\n  king : man :: queen : ?")
    print(f"  Results: {result}")


def demo_attention():
    print("\n" + "=" * 60)
    print("DEMO 4: Symbolic Attention")
    print("=" * 60)

    attn = SymbolicAttention()
    facts = [
        "temperature(sensors, 72)",
        "humidity(sensors, 45)",
        "pressure(sensors, 1013)",
        "forecast(weather, sunny)",
        "alert(storm, active)",
    ]

    weights, values = attn.attend("weather conditions", facts)
    print("\n  Query: 'weather conditions'")
    for val, w in zip(values, weights):
        print(f"    {val}: {w:.3f}")


def demo_logic_parsing():
    print("\n" + "=" * 60)
    print("DEMO 5: Logical Formula Parsing")
    print("=" * 60)

    formulas = [
        "human(socrates) & mortal(X)",
        "rainy(water) | sunny(sky)",
        "~cold(ice)",
        "human(X) -> mortal(X)",
    ]
    for text in formulas:
        f = parse_formula(text)
        print(f"\n  '{text}'")
        print(f"  => {f}")
        print(f"  Variables: {f.variables()}")


def demo_metacognition():
    print("\n" + "=" * 60)
    print("DEMO 6: Metacognitive Self-Reflection")
    print("=" * 60)

    agent = NeurosymbolicAgent()
    agent.learn(
        facts=["A(a)", "B(b)", "C(c)"],
        rules=["rule1: A(X), B(X) -> D(X)"],
    )

    for q in ["D(a)", "D(z)", "E(x)", "D(b)", "D(a)"]:
        agent.ask(q)

    insights = agent.reflect()
    print(f"\n  Current state: {insights['current_state']}")
    print(f"  Avg confidence: {insights['avg_confidence']:.3f}")
    print(f"  Suggestion: {insights['suggestion']}")
    print(f"  Total observations: {insights['total_observations']}")


if __name__ == "__main__":
    demo_basic_reasoning()
    demo_knowledge_graph()
    demo_analogy()
    demo_attention()
    demo_logic_parsing()
    demo_metacognition()
    print("\n" + "=" * 60)
    print("All demos complete!")
    print("=" * 60)
