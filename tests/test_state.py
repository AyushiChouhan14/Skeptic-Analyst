import pytest
from pydantic import ValidationError

from skeptic.state import CriticCheck, Plan, PlanStep, Verdict


def _check(name: str) -> CriticCheck:
    return CriticCheck(description=name, code="print(1)")


def test_plan_rejects_an_empty_step_list():
    with pytest.raises(ValidationError):
        Plan(steps=[])


def test_verdict_requires_three_to_six_checks():
    with pytest.raises(ValidationError):
        Verdict(decision="accept", issues=[], checks=[_check("a"), _check("b")])
    verdict = Verdict(
        decision="revise",
        issues=["totals"],
        checks=[_check("a"), _check("b"), _check("c")],
    )
    assert verdict.decision == "revise"
    assert len(verdict.checks) == 3


def test_plan_step_round_trip():
    step = PlanStep(id=1, goal="Count rows", expected_output="an integer")
    assert Plan(steps=[step]).steps[0].goal == "Count rows"
