"""
CLI — command-line interface for neurosymbol.
"""

import argparse
import json
import sys
import time

from neurosymbol import NeurosymbolicAgent, AgentConfig
from neurosymbol.experiment.benchmark import BenchmarkSuite
from neurosymbol.llm import LLMClient, LLMConfig
from neurosymbol.verified import VerifiedGenerator, VerifiedConfig, extract_code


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


def cmd_generate(args):
    config = VerifiedConfig(
        model=args.model,
        base_url=args.url,
        temperature=args.temperature,
        num_predict=args.max_tokens,
        max_attempts=args.max_attempts,
    )
    gen = VerifiedGenerator(config)
    start = time.perf_counter()
    result = gen.generate(args.prompt, system=args.system or None)
    elapsed = (time.perf_counter() - start) * 1000
    output = result.to_dict()
    output["wall_time_ms"] = round(elapsed, 1)
    print(json.dumps(output, indent=2))


def cmd_gen_python(args):
    config = VerifiedConfig(
        model=args.model,
        base_url=args.url,
        temperature=args.temperature,
        num_predict=args.max_tokens,
        max_attempts=args.max_attempts,
    )
    gen = VerifiedGenerator(config)
    start = time.perf_counter()
    result = gen.generate_python(
        args.prompt, run_tests=args.test, system=args.system or None
    )
    elapsed = (time.perf_counter() - start) * 1000
    output = result.to_dict()
    output["wall_time_ms"] = round(elapsed, 1)
    print(json.dumps(output, indent=2))
    if result.verified:
        print(f"\n--- Verified Python Code ---\n{result.content}")


def cmd_gen_json(args):
    config = VerifiedConfig(
        model=args.model,
        base_url=args.url,
        temperature=args.temperature,
        num_predict=args.max_tokens,
        max_attempts=args.max_attempts,
    )
    gen = VerifiedGenerator(config)
    start = time.perf_counter()
    result = gen.generate_json(args.prompt, system=args.system or None)
    elapsed = (time.perf_counter() - start) * 1000
    output = result.to_dict()
    output["wall_time_ms"] = round(elapsed, 1)
    print(json.dumps(output, indent=2))
    if result.verified:
        print(f"\n--- Verified JSON ---\n{result.content}")


def cmd_gen_sql(args):
    config = VerifiedConfig(
        model=args.model,
        base_url=args.url,
        temperature=args.temperature,
        num_predict=args.max_tokens,
        max_attempts=args.max_attempts,
    )
    gen = VerifiedGenerator(config)
    start = time.perf_counter()
    result = gen.generate_sql(args.prompt, system=args.system or None)
    elapsed = (time.perf_counter() - start) * 1000
    output = result.to_dict()
    output["wall_time_ms"] = round(elapsed, 1)
    print(json.dumps(output, indent=2))
    if result.verified:
        print(f"\n--- Verified SQL ---\n{result.content}")


def cmd_models(args):
    config = LLMConfig(base_url=args.url)
    with LLMClient(config) as client:
        if not client.is_available():
            print(f"Error: Ollama not reachable at {args.url}")
            sys.exit(1)
        models = client.list_models()
        for m in models:
            size_gb = m.get("size", 0) / (1024**3)
            print(
                f"  {m['name']:30s} {size_gb:6.1f} GB  {m.get('modified_at', '')[:10]}"
            )


def _add_llm_args(parser):
    parser.add_argument("--model", "-m", default="gemma4:e4b", help="Ollama model name")
    parser.add_argument(
        "--url", "-u", default="http://localhost:11434", help="Ollama API URL"
    )
    parser.add_argument("--temperature", "-t", type=float, default=0.3)
    parser.add_argument("--max-tokens", type=int, default=4096)
    parser.add_argument("--max-attempts", type=int, default=3)
    parser.add_argument("--system", "-s", default=None, help="System prompt")


def main():
    parser = argparse.ArgumentParser(
        prog="neurosymbol",
        description="Neurosymbolic AI — verified generation framework",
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

    models_p = sub.add_parser("models", help="List available Ollama models")
    models_p.add_argument("--url", "-u", default="http://localhost:11434")
    models_p.set_defaults(func=cmd_models)

    gen_p = sub.add_parser("generate", help="Generate verified output")
    gen_p.add_argument("prompt", help="Generation prompt")
    _add_llm_args(gen_p)
    gen_p.set_defaults(func=cmd_generate)

    py_p = sub.add_parser("gen-python", help="Generate verified Python code")
    py_p.add_argument("prompt", help="What the code should do")
    _add_llm_args(py_p)
    py_p.add_argument(
        "--test", action="store_true", help="Run pytest on generated code"
    )
    py_p.set_defaults(func=cmd_gen_python)

    json_p = sub.add_parser("gen-json", help="Generate verified JSON output")
    json_p.add_argument("prompt", help="What the JSON should contain")
    _add_llm_args(json_p)
    json_p.set_defaults(func=cmd_gen_json)

    sql_p = sub.add_parser("gen-sql", help="Generate verified SQL queries")
    sql_p.add_argument("prompt", help="What the SQL should query")
    _add_llm_args(sql_p)
    sql_p.set_defaults(func=cmd_gen_sql)

    args = parser.parse_args()
    if args.command is None:
        parser.print_help()
        sys.exit(1)
    args.func(args)


if __name__ == "__main__":
    main()
