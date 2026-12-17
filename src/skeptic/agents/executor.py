"""Write code for one plan step and run it until it succeeds or the retry cap hits.

The cap is the total number of executions, including the first try. Feeding the
traceback back is what makes this an agent loop rather than a single completion.
"""

from __future__ import annotations

import json

from skeptic.config import get_settings
from skeptic.llm import call_llm
from skeptic.prompts import load_prompt
from skeptic.sandbox import run_code
from skeptic.state import CodeResponse, PlanStep, StepResult


def _prior_summary(prior: list[dict]) -> list[dict]:
    summary = []
    for item in prior:
        summary.append(
            {
                "step_id": item.get("step_id"),
                "stdout": str(item.get("stdout", ""))[:4000],
                "error": item.get("error"),
            }
        )
    return summary


def execute_step(
    step: PlanStep,
    profile: dict,
    csv_bytes: bytes,
    prior: list[dict],
) -> StepResult:
    settings = get_settings()
    messages: list[dict[str, str]] = [
        {"role": "system", "content": load_prompt("executor.md")},
        {
            "role": "user",
            "content": json.dumps(
                {
                    "step": step.model_dump(),
                    "data_profile": profile,
                    "prior_results": _prior_summary(prior),
                }
            ),
        },
    ]
    last_code = ""
    last_error = "no attempt"
    artifacts: list[str] = []
    stdout = ""
    for _ in range(settings.max_step_retries):
        response = call_llm(messages, response_model=CodeResponse)
        last_code = response.code
        result = run_code(response.code, files={"data.csv": csv_bytes})
        stdout = result.stdout
        artifacts = result.artifacts
        if result.error is None and not result.timed_out:
            return StepResult(
                step_id=step.id,
                code=response.code,
                stdout=stdout,
                error=None,
                artifacts=artifacts,
            )
        last_error = result.error or result.stderr or "execution failed"
        messages.append({"role": "assistant", "content": response.model_dump_json()})
        messages.append(
            {
                "role": "user",
                "content": (
                    "The script failed. Fix it and return JSON again. "
                    "Do not hide the failure by deleting rows unless you report the count.\n" + last_error[:2000]
                ),
            }
        )
    return StepResult(
        step_id=step.id,
        code=last_code,
        stdout=stdout,
        error=last_error,
        artifacts=artifacts,
    )
