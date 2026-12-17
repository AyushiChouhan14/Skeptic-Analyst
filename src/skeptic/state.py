"""Shared memory of one analysis run.

Pydantic models are the only shape that crosses an agent boundary. The graph
stores those models as plain dicts so LangGraph can checkpoint them.
"""

from __future__ import annotations

from typing import Literal, TypedDict

from pydantic import BaseModel, Field, field_validator


class PlanStep(BaseModel):
    id: int
    goal: str
    expected_output: str


class Plan(BaseModel):
    steps: list[PlanStep]

    @field_validator("steps")
    @classmethod
    def step_count(cls, steps: list[PlanStep]) -> list[PlanStep]:
        # A plan that is huge cannot finish inside the time budget.
        if not 1 <= len(steps) <= 6:
            raise ValueError(f"expected 1 to 6 steps, got {len(steps)}")
        return steps


class CodeResponse(BaseModel):
    code: str
    rationale: str


class StepResult(BaseModel):
    step_id: int
    code: str
    stdout: str
    error: str | None = None
    artifacts: list[str] = Field(default_factory=list)


class CriticCheck(BaseModel):
    description: str
    code: str
    passed: bool | None = None
    evidence: str = ""


class Verdict(BaseModel):
    decision: Literal["accept", "revise"]
    issues: list[str] = Field(default_factory=list)
    checks: list[CriticCheck]

    @field_validator("checks")
    @classmethod
    def check_count(cls, checks: list[CriticCheck]) -> list[CriticCheck]:
        # Fewer than three checks is a rubber stamp. More than six blows the budget.
        if not 3 <= len(checks) <= 6:
            raise ValueError("critic must return between 3 and 6 checks")
        return checks


class Report(BaseModel):
    answer: str
    confidence: Literal["high", "medium", "low"]
    confidence_reasons: list[str]
    checks_passed: list[str] = Field(default_factory=list)
    checks_failed: list[str] = Field(default_factory=list)
    caveats: list[str] = Field(default_factory=list)


class JudgeScore(BaseModel):
    """Used only by the benchmark scorer, not by the analysis graph."""

    names_true_cause: bool
    reason: str


class AgentState(TypedDict, total=False):
    run_id: str
    question: str
    csv_path: str
    data_profile: dict
    plan: list
    results: list
    draft_findings: str
    verdict: dict | None
    revision_round: int
    trace: list
    final_report: str | None
    report: dict | None
    confidence: str
    current_step_index: int
    critique_feedback: str
    mode: str
    aborted: bool
    abort_reason: str
    tokens_used: int
    started_at: float
    low_confidence_forced: bool
