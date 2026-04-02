<div align="center">

<img src="https://img.shields.io/badge/Language-Python-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python">
<img src="https://img.shields.io/badge/License-MIT-4CC61E?style=flat-square&logo=osi&logoColor=white" alt="License">
<img src="https://img.shields.io/badge/Version-0.1.0-3B82F6?style=flat-square" alt="Version">
<img src="https://img.shields.io/badge/PRs_Welcome-3B82F6?style=flat-square" alt="PRs Welcome">
<img src="https://img.shields.io/badge/Neurosymbolic-AGI-9333EA?style=flat-square" alt="Neurosymbolic AGI">

<br/>
<br/>

<h3>Neural pattern recognition meets symbolic logic — an open laboratory for AGI experimentation.</h3>

<i>A pure-Python framework that bridges neural embeddings with first-order logic,
knowledge graphs, episodic memory, and metacognitive self-reflection.</i>

<br/>
<br/>

<a href="#installation"><b>Install</b></a>
&ensp;·&ensp;
<a href="#quick-start"><b>Quick Start</b></a>
&ensp;·&ensp;
<a href="#architecture"><b>Architecture</b></a>
&ensp;·&ensp;
<a href="#modules"><b>Modules</b></a>
&ensp;·&ensp;
<a href="#demo"><b>Demo</b></a>

</div>

---

## Why Neurosymbolic?

Pure neural networks learn patterns but can't reason. Pure symbolic systems reason but can't learn. Neurosymbolic AI combines both:

- **Neural layer** — encodes concepts into vector space, discovers patterns, finds similarities
- **Symbolic layer** — applies first-order logic, unification, rule-based inference
- **Bridge** — grounds neural representations in symbolic structures and vice versa
- **Memory** — knowledge graphs, episodic experience, bounded working memory
- **Metacognition** — the system monitors its own reasoning and self-improves

## Installation

```bash
pip install neurosymbol
```

Zero required dependencies beyond numpy and networkx. Optional torch backend for GPU acceleration:

```bash
pip install neurosymbol[torch]
```

## Quick Start

### Ask a reasoning question

```python
from neurosymbol import NeurosymbolicAgent, AgentConfig

agent = NeurosymbolicAgent(AgentConfig(name="my-agent"))

# Teach it facts and rules
agent.learn(
    facts=["human(socrates)", "human(plato)"],
    rules=["mortal: human(X) -> mortal(X)"],
)

# Ask it to reason
result = agent.ask("mortal(socrates)")
print(result.confidence)   # 0.95
print(result.path.value)   # "hybrid"
print(result.explanation)  # Query: mortal(socrates) | Neural similarity: ...
```

### Build a knowledge graph

```python
from neurosymbol import KnowledgeGraph

kg = KnowledgeGraph()
kg.add_triple("Python", "is_a", "programming_language")
kg.add_triple("Python", "used_for", "machine_learning")
kg.add_triple("machine_learning", "subset_of", "artificial_intelligence")

path = kg.shortest_path("Python", "artificial_intelligence")
# ['Python', 'machine_learning', 'artificial_intelligence']
```

### Solve analogies

```python
agent.learn(entities=[Entity("king"), Entity("queen"), Entity("man"), Entity("woman")])
result = agent.analogy("king", "man", "queen")
# [('woman', 0.87), ...]
```

### Run the full demo

```bash
neurosymbol demo
```

### Run benchmarks

```bash
neurosymbol benchmark
```

## Architecture

```
neurosymbol/
├── src/neurosymbol/
│   ├── neural/           # Neural substrate
│   │   ├── encoder.py        # Symbol-to-vector encoding
│   │   ├── pattern.py        # Pattern detection & clustering
│   │   └── embedding.py      # Vector space management
│   ├── symbolic/         # Symbolic backbone
│   │   ├── logic.py          # First-order logic AST
│   │   ├── rules.py          # Production rule engine
│   │   ├── unification.py    # Robinson's unification
│   │   └── reasoner.py       # Forward/backward chaining
│   ├── bridge/           # Neural-symbolic integration
│   │   ├── hybrid.py         # Core hybrid reasoner
│   │   ├── grounding.py      # Bidirectional grounding
│   │   └── attention.py      # Attention over symbols
│   ├── memory/           # Persistent memory
│   │   ├── knowledge.py      # Knowledge graph
│   │   ├── episodic.py       # Experience memory
│   │   └── working.py        # Bounded working memory
│   ├── experiment/       # Experimentation framework
│   │   ├── runner.py         # Experiment runner
│   │   ├── benchmark.py      # Benchmark suite
│   │   └── report.py         # Results reporting
│   └── core/             # AGI layer
│       ├── agent.py          # Top-level orchestrator
│       └── metacognition.py  # Self-reflection & improvement
├── tests/
├── examples/
└── pyproject.toml
```

## Modules

### Neural Layer

| Component | Purpose |
|---|---|
| `ConceptEncoder` | Deterministic hash-based symbol-to-vector encoding |
| `PatternRecognizer` | Clustering, sequence detection, anomaly identification |
| `EmbeddingSpace` | Nearest-neighbor search, analogies, vector arithmetic |

### Symbolic Layer

| Component | Purpose |
|---|---|
| `Atom, And, Or, Not, Implies` | First-order logic formula AST |
| `RuleEngine` | Forward chaining, backward chaining, variable unification |
| `Reasoner` | High-level query interface with proof explanation |

### Bridge Layer

| Component | Purpose |
|---|---|
| `HybridReasoner` | Routes queries between neural and symbolic, combines results |
| `GroundingEngine` | Bidirectional symbol-to-vector and vector-to-symbol mapping |
| `SymbolicAttention` | Neural attention mechanism over symbolic structures |

### Memory Layer

| Component | Purpose |
|---|---|
| `KnowledgeGraph` | NetworkX-backed entity/relation graph with neural embeddings |
| `EpisodicMemory` | Time-indexed experience storage with similarity retrieval |
| `WorkingMemory` | Capacity-limited active buffer with activation decay |

### AGI Layer

| Component | Purpose |
|---|---|
| `NeurosymbolicAgent` | Orchestrates all components into a unified reasoning agent |
| `MetacognitiveMonitor` | Self-monitors reasoning, detects failures, triggers strategy switches |

## Demo

```
$ neurosymbol demo

Query: mortal(socrates)
Answer: True
Confidence: 0.950
Path: hybrid
Explanation: Query: mortal(socrates) | Neural: 0.42 | Symbolic: proven

Path from Python to AI: ['Python', 'machine_learning', 'artificial_intelligence']
king : man :: queen : ? [('woman', 0.87)]
```

## Development

```bash
git clone https://github.com/avasis-ai/neurosymbol
cd neurosymbol
pip install -e ".[dev]"
pytest tests/ -v
```

## Links

- **Repository**: https://github.com/avasis-ai/neurosymbol
- **PyPI**: https://pypi.org/project/neurosymbol
- **Issues**: https://github.com/avasis-ai/neurosymbol/issues

---

<div align="center">
<i>Part of the <a href="https://github.com/avasis-ai">AVASIS AI</a> open-source ecosystem</i>
</div>
