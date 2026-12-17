"""Command line entry: `python -m skeptic.cli data.csv "question"`."""

from __future__ import annotations

import argparse
import os
import sys
from contextlib import nullcontext

from skeptic.config import get_settings
from skeptic.graph import iter_analysis
from skeptic.llm import use_llm
from skeptic.scripted import ScriptedLLM


def _print_event(node: str, snapshot: dict) -> None:
    print(f"\n--- {node} ---")
    if node == "profiler":
        shape = (snapshot.get("data_profile") or {}).get("shape") or {}
        print(f"rows={shape.get('rows')} columns={shape.get('columns')}")
        dates = (snapshot.get("data_profile") or {}).get("date_columns") or []
        print(f"date_columns={dates}")
    elif node == "planner":
        for step in snapshot.get("plan") or []:
            print(f"{step['id']}. {step['goal']}")
    elif node == "executor":
        result = (snapshot.get("results") or [None])[-1]
        if result:
            print(f"step {result['step_id']} error={result.get('error')}")
            print(result.get("stdout") or "")
    elif node == "critic":
        verdict = snapshot.get("verdict") or {}
        print(f"decision={verdict.get('decision')} round={snapshot.get('revision_round')}")
        for check in verdict.get("checks") or []:
            print(f"- passed={check.get('passed')} {check.get('description')}: {check.get('evidence')}")
    elif node == "reporter":
        print(snapshot.get("final_report") or "")
        print(f"tokens={snapshot.get('tokens_used')} revisions={snapshot.get('revision_round')}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run Skeptic Analyst on one CSV.")
    parser.add_argument("csv", help="Path to a CSV file")
    parser.add_argument("question", help="Business question to answer")
    parser.add_argument(
        "--mode",
        choices=["full", "planner", "executor"],
        default="full",
        help="full = critic loop, planner = plan then execute, executor = one step and no critic",
    )
    args = parser.parse_args(argv)
    scripted = os.getenv("SKEPTIC_SCRIPTED") == "1"
    if scripted:
        context = use_llm(ScriptedLLM())
    elif not get_settings().has_api_key:
        print(
            "Set GROQ_API_KEY or GEMINI_API_KEY, or set SKEPTIC_SCRIPTED=1 for the offline demo.",
            file=sys.stderr,
        )
        return 2
    else:
        context = nullcontext()
    with context:
        for node, snapshot in iter_analysis(args.question, args.csv, args.mode):
            _print_event(node, snapshot)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
