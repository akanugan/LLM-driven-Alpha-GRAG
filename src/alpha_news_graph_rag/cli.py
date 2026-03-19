from __future__ import annotations

import argparse

from .pipeline import run_pipeline


def main() -> None:
    parser = argparse.ArgumentParser(description="LLM-driven news alpha with Graph RAG")
    sub = parser.add_subparsers(dest="cmd", required=True)

    run_p = sub.add_parser("run", help="Run pipeline")
    run_p.add_argument("--config", required=True, help="Path to YAML config")

    args = parser.parse_args()

    if args.cmd == "run":
        result = run_pipeline(args.config)
        # Print minimal summary.
        metrics = result.get("metrics", {})
        print("Run complete.")
        if metrics:
            print("Metrics:", metrics)


if __name__ == "__main__":
    main()

