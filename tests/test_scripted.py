import json

from skeptic.scripted import ScriptedLLM
from skeptic.state import Report


def test_scripted_report_reads_findings_nested_in_the_prompt():
    stdout = json.dumps({"findings": {"rows": 4, "biggest_month_drop": {"month": "2024-03"}}})
    messages = [
        {
            "role": "user",
            "content": json.dumps({"results": [{"step_id": 1, "stdout": stdout, "error": None}]}),
        }
    ]
    report = ScriptedLLM()(messages, response_model=Report)
    assert "Rows read: 4." in report["answer"]
    assert "2024-03" in report["answer"]
    assert "did not return findings" not in report["answer"]
