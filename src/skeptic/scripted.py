"""Deterministic stand-in for the model, used by tests, the demo, and smoke benchmarks.

The sandbox, the graph, and the revision cap still run for real. Only the
prose is scripted, so a missing API key cannot be mistaken for a measured
model score. Benchmark rows from this path are labeled `scripted`.
"""

from __future__ import annotations

import json
from typing import Any

from pydantic import BaseModel

STEP_REVENUE = """
import json
import pandas as pd

df = pd.read_csv("/work/data.csv")
df["date"] = pd.to_datetime(df["date"], format="mixed", errors="coerce")
df["units"] = pd.to_numeric(df["units"], errors="coerce")
df["price"] = pd.to_numeric(df["price"], errors="coerce")
df["revenue"] = df["units"] * df["price"]
work = df.dropna(subset=["date", "revenue"]).copy()
work["month"] = work["date"].dt.to_period("M").astype(str)
totals = work.groupby("month")["revenue"].sum().sort_index()
by_region = work.groupby(["month", "region"])["revenue"].sum().reset_index()
drop = None
if len(totals) >= 2:
    delta = totals.diff()
    month = delta.idxmin()
    drop = {
        "month": None if month is None else str(month),
        "delta": float(delta.loc[month]),
        "revenue": float(totals.loc[month]),
    }
lowest = by_region.sort_values("revenue").head(3)

def _plain(value):
    if hasattr(value, "item"):
        return value.item()
    raise TypeError(type(value).__name__)

print(json.dumps({
    "findings": {
        "rows": int(len(df)),
        "biggest_month_drop": drop,
        "lowest_region_months": lowest.to_dict(orient="records"),
    }
}, default=_plain))
"""

STEP_QUALITY = """
import json
import pandas as pd

df = pd.read_csv("/work/data.csv")
dup_rows = int(df.duplicated().sum())
dup_orders = int(df["order_id"].duplicated().sum()) if "order_id" in df.columns else 0
nulls = {str(column): int(count) for column, count in df.isna().sum().items()}
print(json.dumps({
    "findings": {
        "duplicate_rows": dup_rows,
        "duplicate_order_ids": dup_orders,
        "null_counts": nulls,
    }
}))
"""

CHECK_ROWS = """
import json
import pandas as pd

df = pd.read_csv("/work/data.csv")
count = int(len(df))
print(json.dumps({"passed": count > 0, "evidence": "rows=" + str(count)}))
"""

CHECK_COLUMNS = """
import json
import pandas as pd

df = pd.read_csv("/work/data.csv")
needed = ["date", "region", "product", "units", "price", "order_id"]
missing = [column for column in needed if column not in df.columns]
print(json.dumps({"passed": len(missing) == 0, "evidence": "missing=" + str(missing)}))
"""

CHECK_REVENUE = """
import json
import math
import pandas as pd

df = pd.read_csv("/work/data.csv")
units = pd.to_numeric(df["units"], errors="coerce")
price = pd.to_numeric(df["price"], errors="coerce")
total = float((units * price).sum(skipna=True))
print(json.dumps({
    "passed": math.isfinite(total),
    "evidence": "recomputed_revenue=" + format(total, ".2f"),
}))
"""

CHECK_FAIL = """
import json
print(json.dumps({"passed": False, "evidence": "totals do not reconcile"}))
"""


def _current_step_id(messages: list[dict[str, str]]) -> int:
    """Read the step id this process put in the prompt. This is not model output."""
    for message in reversed(messages):
        content = message.get("content", "")
        try:
            payload = json.loads(content)
        except json.JSONDecodeError:
            continue
        step = payload.get("step") if isinstance(payload, dict) else None
        if isinstance(step, dict) and "id" in step:
            return int(step["id"])
    return 1


def _collect_findings(value: Any, found: list[Any]) -> None:
    """Pull sandbox JSON out of a prompt. Stdout is a string nested inside the prompt JSON."""
    if isinstance(value, dict):
        if "findings" in value:
            found.append(value["findings"])
        for item in value.values():
            _collect_findings(item, found)
        return
    if isinstance(value, list):
        for item in value:
            _collect_findings(item, found)
        return
    if isinstance(value, str) and "findings" in value:
        try:
            parsed = json.loads(value)
        except json.JSONDecodeError:
            return
        _collect_findings(parsed, found)


def _round_num(value: Any) -> Any:
    if isinstance(value, float):
        return round(value, 2)
    return value


def _summarize_findings(found: list[Any]) -> str:
    """Turn sandbox JSON into sentences. The numbers still come only from that JSON."""
    lines = ["Figures computed in the sandbox:"]
    for item in found:
        if not isinstance(item, dict):
            continue
        if "rows" in item:
            lines.append(f"- Rows read: {item['rows']}.")
        drop = item.get("biggest_month_drop") or {}
        if isinstance(drop, dict) and drop.get("month"):
            lines.append(
                "- Largest month-to-month revenue drop: "
                f"{drop.get('month')} (delta {_round_num(drop.get('delta'))}, "
                f"revenue {_round_num(drop.get('revenue'))})."
            )
        lowest = item.get("lowest_region_months") or []
        if lowest and isinstance(lowest[0], dict):
            first = lowest[0]
            lines.append(
                "- Lowest region-month: "
                f"{first.get('region')} in {first.get('month')} "
                f"(revenue {_round_num(first.get('revenue'))})."
            )
        if "duplicate_order_ids" in item:
            lines.append(
                f"- Duplicate rows: {item.get('duplicate_rows')}. "
                f"Duplicate order ids: {item.get('duplicate_order_ids')}. "
                f"Null counts: {item.get('null_counts')}."
            )
    if len(lines) == 1:
        lines.append(json.dumps(found, indent=2, default=str))
    return "\n".join(lines)


def _findings_from_messages(messages: list[dict[str, str]]) -> str:
    found: list[Any] = []
    for message in messages:
        _collect_findings(message.get("content", ""), found)
    if not found:
        return "The sandbox did not return findings."
    return _summarize_findings(found)


class ScriptedLLM:
    """Pick a valid object from the response model name, not from a free-text parse."""

    def __init__(
        self,
        report_answer: str | None = None,
        always_revise: bool = False,
        fail_once: bool = False,
        force_failed_check: bool = False,
        n_steps: int = 2,
    ) -> None:
        self.report_answer = report_answer
        self.always_revise = always_revise
        self.fail_once = fail_once
        self.force_failed_check = force_failed_check
        self.n_steps = n_steps
        self._failed = False
        self.calls: list[str] = []

    def __call__(
        self,
        messages: list[dict[str, str]],
        response_model: type[BaseModel] | None = None,
        temperature: float = 0.2,
    ) -> Any:
        name = response_model.__name__ if response_model is not None else "text"
        self.calls.append(name)
        if response_model is None:
            return "ok"
        if name == "Plan":
            return {"steps": self._steps()}
        if name == "CodeResponse":
            return self._code(messages)
        if name == "Verdict":
            return self._verdict()
        if name == "Report":
            return self._report(messages)
        if name == "JudgeScore":
            answer = (self.report_answer or "").lower()
            return {"names_true_cause": "true cause" in answer, "reason": "scripted judge"}
        raise RuntimeError(f"ScriptedLLM has no response for {name}")

    def _steps(self) -> list[dict[str, Any]]:
        catalog = [
            {
                "id": 1,
                "goal": "Compute revenue by month and region and identify the largest drop.",
                "expected_output": "JSON with monthly revenue and the biggest month-to-month drop.",
            },
            {
                "id": 2,
                "goal": "Check whether duplicates, nulls, or duplicate order ids explain that change.",
                "expected_output": "JSON with duplicate counts and null counts.",
            },
        ]
        return catalog[: self.n_steps]

    def _code(self, messages: list[dict[str, str]]) -> dict[str, str]:
        if self.fail_once and not self._failed:
            self._failed = True
            return {"code": "raise RuntimeError('bad code')", "rationale": "First attempt fails on purpose."}
        if _current_step_id(messages) == 2:
            return {"code": STEP_QUALITY, "rationale": "Count duplicates and nulls from the raw file."}
        return {"code": STEP_REVENUE, "rationale": "Compute revenue from units times price."}

    def _verdict(self) -> dict[str, Any]:
        checks = [
            {"description": "The file has rows.", "code": CHECK_ROWS},
            {"description": "The expected sales columns are present.", "code": CHECK_COLUMNS},
            {
                "description": "Revenue can be recomputed from units and price.",
                "code": CHECK_FAIL if self.force_failed_check else CHECK_REVENUE,
            },
        ]
        decision = "revise" if self.always_revise or self.force_failed_check else "accept"
        issues = ["Scripted critic requested another pass."] if decision == "revise" else []
        return {"decision": decision, "issues": issues, "checks": checks}

    def _report(self, messages: list[dict[str, str]]) -> dict[str, Any]:
        extracted = _findings_from_messages(messages)
        if self.report_answer:
            answer = self.report_answer.strip() + "\n\n" + extracted
        else:
            answer = extracted
        low = self.always_revise or self.force_failed_check
        return {
            "answer": answer,
            "confidence": "low" if low else "medium",
            "confidence_reasons": ["This sentence came from the scripted demo model, not a live LLM."],
            "checks_passed": [],
            "checks_failed": [],
            "caveats": ["Scripted demo path. Do not quote this run as a model-quality result."],
        }
