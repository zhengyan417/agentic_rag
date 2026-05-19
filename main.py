import argparse
import logging
import os
import warnings
from pathlib import Path

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

from src.agentic_rag import bootstrap


def cli():
    project_root = Path(__file__).resolve().parent
    default_config = project_root / "config" / "config.yaml"

    parser = argparse.ArgumentParser(description="Agentic RAG demo")
    parser.add_argument("--config", default=str(default_config), help="Path to config yaml")

    sub = parser.add_subparsers(dest="command", required=True)
    ask_p = sub.add_parser("ask", help="Run a single question through the pipeline")
    ask_p.add_argument("question", help="User question")

    eval_p = sub.add_parser("eval", help="Run RAGAS metrics on sample set from config")

    args = parser.parse_args()
    agent = bootstrap(args.config)

    if args.command == "ask":
        result = agent.run(args.question)
        print("\n=== Answer ===")
        print(result["answer"])
        print("\nCritique:", result["critique"])
        print("\nUsed external search:", result["used_external"])
    elif args.command == "eval":
        from src.evaluation import run_ragas  # lazy import to avoid ragas warnings during ask
        import yaml

        cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
        questions = cfg.get("evaluation", {}).get("sample_questions", [])
        metrics = run_ragas(agent, questions)
        print(metrics)


if __name__ == "__main__":
    cli()
