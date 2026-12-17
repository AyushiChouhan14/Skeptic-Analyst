"""Write the final answer from verified outputs only.

When the revision cap is hit, confidence is forced to low in code. The model
is asked to do the same, but the flag does not depend on it complying.
"""

from __future__ import annotations

import json

from skeptic.llm import call_llm
from skeptic.prompts import load_prompt
from skeptic.state import Report


def write_report(
    question: str,
    draft: str,
    results: list[dict],
    verdict: dict | None,
    *,
    force_low: bool,
    abort_reason: str = "",
) -> Report:
    messages = [
        {"role": "system", "content": load_prompt("reporter.md")},
        {
            "role": "user",
            "content": json.dumps(
                {
                    "question": question,
                    "draft_findings": draft[:8000],
                    "results": [
                        {
                            "step_id": item.get("step_id"),
                            "stdout": str(item.get("stdout", ""))[:4000],
                            "error": item.get("error"),
                        }
                        for item in results
                    ],
                    "verdict": verdict,
                    "force_low_confidence": force_low,
                    "abort_reason": abort_reason,
                }
            ),
        },
    ]
    report = call_llm(messages, response_model=Report)
    checks = (verdict or {}).get("checks") or []
    passed = [check["description"] for check in checks if check.get("passed") is True]
    failed = [check["description"] for check in checks if check.get("passed") is False]
    reasons = list(report.confidence_reasons)
    caveats = list(report.caveats)
    confidence = report.confidence
    if force_low:
        confidence = "low"
        note = "Unresolved issues remain, so confidence is low."
        if note not in reasons:
            reasons.insert(0, note)
        if abort_reason and abort_reason not in caveats:
            caveats.append(abort_reason)
        for issue in (verdict or {}).get("issues") or []:
            if issue not in caveats:
                caveats.append(issue)
    return report.model_copy(
        update={
            "confidence": confidence,
            "confidence_reasons": reasons,
            "checks_passed": passed,
            "checks_failed": failed,
            "caveats": caveats,
        }
    )


def render_report(report: Report, state: dict) -> str:
    """Markdown the CLI and the UI both show. Built in code so the checks cannot be dropped."""
    lines = [
        report.answer.strip(),
        "",
        f"**Confidence:** {report.confidence}",
        "",
        "## Why this confidence",
    ]
    lines.extend(f"- {reason}" for reason in report.confidence_reasons)
    lines.append("")
    lines.append("## What I checked")
    checks = (state.get("verdict") or {}).get("checks") or []
    if not checks:
        lines.append("- No critic checks ran for this configuration.")
    for check in checks:
        status = {True: "passed", False: "failed"}.get(check.get("passed"), "inconclusive")
        lines.append(f"- [{status}] {check.get('description')}: {check.get('evidence')}")
    if report.caveats:
        lines.append("")
        lines.append("## Caveats")
        lines.extend(f"- {caveat}" for caveat in report.caveats)
    if state.get("abort_reason"):
        lines.append("")
        lines.append(f"Run stopped early: {state['abort_reason']}")
    return "\n".join(lines).strip() + "\n"
