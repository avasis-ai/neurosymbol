"""
CLI — command-line interface for neurosymbol.
"""

import argparse
import json
import sys

from neurosymbol import NeurosymbolicAgent, AgentConfig
from neurosymbol.experiment.benchmark import BenchmarkSuite


def cmd_demo(args):
    agent = NeurosymbolicAgent(AgentConfig(name="demo"))
    agent.learn(
        facts=["human(socrates)", "human(plato)", "mortal(X) -> human(X)"],
        rules=["mortal_rule: human(X) -> mortal(X)"],
        entities=[
            __import__("neurosymbol.memory.knowledge", fromlist=["Entity"]).Entity(
                "socrates", "philosopher", {"era": "ancient"}
            ),
            __import__("neurosymbol.memory.knowledge", fromlist=["Entity"]).Entity(
                "plato", "philosopher", {"era": "ancient"}
            ),
        ],
    )
    result = agent.ask("mortal(socrates)")
    print(f"Query: mortal(socrates)")
    print(f"Answer: {result.answer}")
    print(f"Confidence: {result.confidence:.3f}")
    print(f"Path: {result.path.value}")
    print(f"Explanation: {result.explanation}")
    print(f"\nInsights: {json.dumps(agent.reflect(), indent=2, default=str)}")


def cmd_benchmark(args):
    suite = BenchmarkSuite()
    results = suite.run_all()
    report = suite.report()
    print(report.summary())


def cmd_ask(args):
    agent = NeurosymbolicAgent(AgentConfig(name="interactive"))
    agent.learn(facts=args.facts or [])
    result = agent.ask(args.query)
    print(
        json.dumps(
            {
                "query": args.query,
                "answer": str(result.answer),
                "confidence": result.confidence,
                "path": result.path.value,
                "explanation": result.explanation,
            },
            indent=2,
        )
    )


def cmd_stats(args):
    agent = NeurosymbolicAgent()
    print(json.dumps(agent.stats(), indent=2, default=str))


def main():
    parser = argparse.ArgumentParser(
        prog="neurosymbol",
        description="Neurosymbolic AGI experimentation framework",
    )
    sub = parser.add_subparsers(dest="command")

    demo_p = sub.add_parser("demo", help="Run interactive demo")
    demo_p.set_defaults(func=cmd_demo)

    bench_p = sub.add_parser("benchmark", help="Run benchmark suite")
    bench_p.set_defaults(func=cmd_benchmark)

    ask_p = sub.add_parser("ask", help="Ask a reasoning query")
    ask_p.add_argument("query", help="Query to reason about")
    ask_p.add_argument("--facts", "-f", nargs="*", help="Facts to load")
    ask_p.set_defaults(func=cmd_ask)

    stats_p = sub.add_parser("stats", help="Show system statistics")
    stats_p.set_defaults(func=cmd_stats)

    args = parser.parse_args()
    if args.command is None:
        parser.print_help()
        sys.exit(1)
    args.func(args)


if __name__ == "__main__":
    main()
