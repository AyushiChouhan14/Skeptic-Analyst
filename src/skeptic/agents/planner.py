"""Turn a question and a data profile into a validated plan."""

from __future__ import annotations

import json

from skeptic.llm import call_llm
from skeptic.prompts import load_prompt
from skeptic.state import Plan


def plan_analysis(question: str, profile: dict, critique: str = "") -> Plan:
    messages = [
        {"role": "system", "content": load_prompt("planner.md")},
        {
            "role": "user",
            "content": json.dumps(
                {
                    "question": question,
                    "data_profile": profile,
                    "critique_feedback": critique,
                }
            ),
        },
    ]
    return call_llm(messages, response_model=Plan)
