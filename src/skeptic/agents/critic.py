"""Ask for checks, run them, and only then decide accept or revise.

A check that fails overrides an accept. A check that crashes is inconclusive:
counting crashes as failures made the loop burn every revision on broken
critic code instead of on evidence. The revision cap still stops a critic
that simply refuses to accept.
"""

from __future__ import annotations

import json

from skeptic.llm import call_llm, extract_json_object
from skeptic.prompts import load_prompt
from skeptic.sandbox import RunResult, run_code
from skeptic.state import Verdict


def _interpret(result: RunResult) -> tuple[bool | None, str]:
    if result.timed_out or result.error:
        return None, (result.error or result.stderr or "check failed to run")[:500]
    try:
        payload = json.loads(extract_json_object(result.stdout))
    except json.JSONDecodeError:
        return None, result.stdout[:500]
    passed = payload.get("passed")
    evidence = str(payload.get("evidence", ""))
    if not isinstance(passed, bool):
        return None, evidence or result.stdout[:500]
    return passed, evidence


def critique(
    question: str,
    plan: list[dict],
    results: list[dict],
    draft: str,
    profile: dict,
    csv_bytes: bytes,
) -> Verdict:
    messages = [
        {"role": "system", "content": load_prompt("critic.md")},
        {
            "role": "user",
            "content": json.dumps(
                {
                    "question": question,
                    "data_profile": profile,
                    "plan": plan,
                    "results": [
                        {
                            "step_id": item.get("step_id"),
                            "code": item.get("code"),
                            "stdout": str(item.get("stdout", ""))[:4000],
                            "error": item.get("error"),
                        }
                        for item in results
                    ],
                    "draft_findings": draft[:8000],
                }
            ),
        },
    ]
    proposed = call_llm(messages, response_model=Verdict)
    executed = []
    for check in proposed.checks:
        result = run_code(check.code, files={"data.csv": csv_bytes})
        passed, evidence = _interpret(result)
        executed.append(check.model_copy(update={"passed": passed, "evidence": evidence}))

    decision = proposed.decision
    issues = list(proposed.issues)
    for check in executed:
        if check.passed is False:
            decision = "revise"
            message = f"Check failed: {check.description}. Evidence: {check.evidence}"
            if message not in issues:
                issues.append(message)
    return Verdict(decision=decision, issues=issues, checks=executed)
