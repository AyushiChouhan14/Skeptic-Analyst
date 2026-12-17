"""Run configs A, B, and C and write benchmark/results/results.csv.

`--fake` uses the scripted model so the pipeline can be checked with no API
key. Those rows are marked llm_mode=scripted. They are not a quality claim.
A live run (no --fake) is what belongs in the README table.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from contextlib import nullcontext
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from benchmark.generate_datasets import generate  # noqa: E402
from benchmark.scoring import score_report  # noqa: E402
from skeptic.config import get_settings  # noqa: E402
from skeptic.graph import run_analysis  # noqa: E402
from skeptic.llm import use_llm  # noqa: E402
from skeptic.scripted import ScriptedLLM  # noqa: E402

CONFIGS = {"A": "executor", "B": "planner", "C": "full"}
QUESTION = "What is the main reason the sales figures change? Name the region or product, the month, and the mechanism."


def _load_answers(folder: Path) -> list[dict]:
    path = folder / "answers.json"
    if not path.exists():
        generate(folder)
    return json.loads(path.read_text(encoding="utf-8"))


def _write_svg(path: Path, summary: dict[str, float]) -> None:
    width, height = 480, 220
    labels = list(summary)
    bar_width = 80
    gap = 40
    max_value = 1.0
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}">',
        '<rect width="100%" height="100%" fill="white"/>',
        '<text x="16" y="24" font-family="sans-serif" font-size="14">Correct rate by config</text>',
    ]
    for index, label in enumerate(labels):
        value = summary[label]
        bar_height = int((value / max_value) * 120)
        x = 40 + index * (bar_width + gap)
        y = 160 - bar_height
        parts.append(f'<rect x="{x}" y="{y}" width="{bar_width}" height="{bar_height}" fill="#3d5a80"/>')
        parts.append(f'<text x="{x}" y="180" font-family="sans-serif" font-size="12">{label} {value:.0%}</text>')
    parts.append("</svg>")
    path.write_text("\n".join(parts), encoding="utf-8")


def run(fake: bool, limit: int | None, repeats: int, configs: list[str]) -> Path:
    if not fake and not get_settings().has_api_key:
        raise SystemExit("No API key. Re-run with --fake for a smoke benchmark, or set GROQ_API_KEY.")
    folder = ROOT / "benchmark" / "datasets"
    answers = _load_answers(folder)
    if limit is not None:
        answers = answers[:limit]
    results_dir = ROOT / "benchmark" / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict] = []
    for answer in answers:
        csv_path = folder / answer["file"]
        for name in configs:
            mode = CONFIGS[name]
            for repeat in range(repeats):
                started = time.perf_counter()
                model = ScriptedLLM(report_answer=answer["plain_explanation"]) if fake else None
                context = use_llm(model) if model is not None else nullcontext()
                with context:
                    final = run_analysis(QUESTION, str(csv_path), mode=mode)  # type: ignore[arg-type]
                elapsed = time.perf_counter() - started
                report = final.get("final_report") or ""
                scored = score_report(
                    report,
                    answer,
                    confidence=final.get("confidence"),
                    use_llm=not fake,
                )
                rows.append(
                    {
                        "dataset": answer["id"],
                        "cause": answer["cause"],
                        "is_trap": answer["is_trap"],
                        "config": name,
                        "repeat": repeat,
                        "correct": int(bool(scored["correct"])),
                        "false_confident": int(bool(scored["false_confident"])),
                        "steps": len(final.get("results") or []),
                        "tokens": final.get("tokens_used") or 0,
                        "seconds": round(elapsed, 2),
                        "revision_round": final.get("revision_round") or 0,
                        "llm_mode": "scripted" if fake else "live",
                    }
                )
                print(f"{answer['id']} {name} correct={rows[-1]['correct']} seconds={rows[-1]['seconds']}")
    out = results_dir / "results.csv"
    with out.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary: dict[str, float] = {}
    for name in configs:
        subset = [row for row in rows if row["config"] == name]
        summary[name] = sum(row["correct"] for row in subset) / len(subset)
    _write_svg(results_dir / "correct_rate.svg", summary)
    print(f"wrote {out}")
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark Skeptic Analyst configs A, B, and C.")
    parser.add_argument("--fake", action="store_true", help="Scripted model, live sandbox. Not a quality score.")
    parser.add_argument("--limit", type=int, default=None, help="Only the first N datasets.")
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--configs", default="A,B,C")
    args = parser.parse_args()
    configs = [item.strip().upper() for item in args.configs.split(",") if item.strip()]
    unknown = [item for item in configs if item not in CONFIGS]
    if unknown:
        raise SystemExit(f"Unknown configs: {unknown}. Use A, B, C.")
    run(fake=args.fake, limit=args.limit, repeats=args.repeats, configs=configs)


if __name__ == "__main__":
    main()
