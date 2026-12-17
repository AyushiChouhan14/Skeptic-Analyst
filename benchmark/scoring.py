"""Score a finished report against a known cause.

Keyword match is the part that is stable in CI. The optional model judge is
an extra opinion, and a report counts as correct only when both agree.
When no API key is set, the keyword result stands alone and `judge` is null.
"""

from __future__ import annotations

from skeptic.config import get_settings
from skeptic.llm import call_llm
from skeptic.state import JudgeScore


def keyword_hit(report: str, answer: dict) -> bool:
    text = (report or "").lower()
    required = [str(item).lower() for item in answer.get("required_keywords") or []]
    if not required:
        return False
    return all(item in text for item in required)


def _judge(report: str, answer: dict) -> bool:
    messages = [
        {
            "role": "system",
            "content": (
                "You score an analysis report. names_true_cause is true only when the "
                "report states the same mechanism as the reference, not a decoy."
            ),
        },
        {
            "role": "user",
            "content": (
                f"Reference cause:\n{answer.get('plain_explanation')}\n\n"
                f"Decoy, if any:\n{answer.get('decoy')}\n\n"
                f"Report:\n{report}"
            ),
        },
    ]
    scored = call_llm(messages, response_model=JudgeScore)
    return bool(scored.names_true_cause)


def score_report(
    report: str,
    answer: dict,
    confidence: str | None = None,
    use_llm: bool = False,
) -> dict:
    hit = keyword_hit(report, answer)
    judge: bool | None = None
    if use_llm and get_settings().has_api_key:
        judge = _judge(report, answer)
    correct = hit if judge is None else bool(hit and judge)
    return {
        "correct": correct,
        "keyword_hit": hit,
        "judge": judge,
        "false_confident": confidence == "high" and not correct,
    }
