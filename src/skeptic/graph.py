"""LangGraph wiring. Nodes do the work. This file decides what runs next.

Revision cap: the critic may send the plan back at most `max_revision_rounds`
times. The round counter increments when the critic says revise. When the
counter reaches the cap, the next edge goes to the reporter with low confidence
instead of planning again.
"""

from __future__ import annotations

import json
import time
import uuid
from collections.abc import Iterator
from pathlib import Path
from typing import Literal

from langgraph.graph import END, START, StateGraph

from skeptic.agents.critic import critique
from skeptic.agents.executor import execute_step
from skeptic.agents.planner import plan_analysis
from skeptic.agents.profiler import profile_csv
from skeptic.agents.reporter import render_report, write_report
from skeptic.config import get_settings
from skeptic.state import AgentState, PlanStep
from skeptic.tracing import bind_run, collect_traces, current_trace, log_run

Mode = Literal["full", "planner", "executor"]


def initial_state(question: str, csv_path: str, mode: Mode = "full") -> dict:
    return {
        "run_id": uuid.uuid4().hex,
        "question": question,
        "csv_path": str(csv_path),
        "data_profile": {},
        "plan": [],
        "results": [],
        "draft_findings": "",
        "verdict": None,
        "revision_round": 0,
        "trace": [],
        "final_report": None,
        "report": None,
        "confidence": "",
        "current_step_index": 0,
        "critique_feedback": "",
        "mode": mode,
        "aborted": False,
        "abort_reason": "",
        "tokens_used": 0,
        "started_at": time.time(),
        "low_confidence_forced": False,
    }


def _token_sum(records: list[dict]) -> int:
    return sum(int(item.get("input_tokens") or 0) + int(item.get("output_tokens") or 0) for item in records)


def _trace_snapshot() -> tuple[list[dict], int]:
    records = current_trace()
    return records, _token_sum(records)


def budget_problem(state: dict) -> str:
    settings = get_settings()
    if int(state.get("tokens_used") or 0) >= settings.max_tokens_per_run:
        return "token budget exceeded"
    started = float(state.get("started_at") or time.time())
    if time.time() - started >= settings.max_wall_clock_seconds:
        return "time budget exceeded"
    return ""


def build_draft(results: list[dict]) -> str:
    parts = []
    for item in results:
        parts.append(
            "\n".join(
                [
                    f"Step {item.get('step_id')}",
                    f"stdout: {item.get('stdout', '')}",
                    f"error: {item.get('error')}",
                ]
            )
        )
    return "\n\n".join(parts)


def profiler_node(state: dict) -> dict:
    problem = budget_problem(state)
    trace, tokens = _trace_snapshot()
    if problem:
        return {"aborted": True, "abort_reason": problem, "trace": trace, "tokens_used": tokens}
    profile = profile_csv(state["csv_path"])
    return {"data_profile": profile, "trace": trace, "tokens_used": tokens}


def planner_node(state: dict) -> dict:
    trace, tokens = _trace_snapshot()
    if state.get("aborted"):
        return {"trace": trace, "tokens_used": tokens}
    problem = budget_problem({**state, "tokens_used": tokens})
    if problem:
        return {"aborted": True, "abort_reason": problem, "trace": trace, "tokens_used": tokens}
    if state.get("mode") == "executor":
        step = PlanStep(
            id=1,
            goal=state["question"],
            expected_output="JSON findings that answer the question from /work/data.csv.",
        )
        plan = [step.model_dump()]
    else:
        planned = plan_analysis(
            state["question"],
            state.get("data_profile") or {},
            state.get("critique_feedback") or "",
        )
        plan = [step.model_dump() for step in planned.steps]
        trace, tokens = _trace_snapshot()
    return {
        "plan": plan,
        "results": [],
        "current_step_index": 0,
        "verdict": None,
        "trace": trace,
        "tokens_used": tokens,
    }


def executor_node(state: dict) -> dict:
    trace, tokens = _trace_snapshot()
    problem = budget_problem({**state, "tokens_used": tokens})
    if state.get("aborted") or problem:
        reason = state.get("abort_reason") or problem
        return {
            "aborted": True,
            "abort_reason": reason,
            "draft_findings": build_draft(state.get("results") or []),
            "trace": trace,
            "tokens_used": tokens,
        }
    index = int(state.get("current_step_index") or 0)
    step = PlanStep.model_validate(state["plan"][index])
    csv_bytes = Path(state["csv_path"]).read_bytes()
    result = execute_step(step, state.get("data_profile") or {}, csv_bytes, state.get("results") or [])
    results = list(state.get("results") or []) + [result.model_dump()]
    trace, tokens = _trace_snapshot()
    update = {
        "results": results,
        "current_step_index": index + 1,
        "trace": trace,
        "tokens_used": tokens,
    }
    if index + 1 >= len(state.get("plan") or []):
        update["draft_findings"] = build_draft(results)
    return update


def critic_node(state: dict) -> dict:
    trace, tokens = _trace_snapshot()
    problem = budget_problem({**state, "tokens_used": tokens})
    if state.get("aborted") or problem:
        reason = state.get("abort_reason") or problem
        return {"aborted": True, "abort_reason": reason, "trace": trace, "tokens_used": tokens}
    csv_bytes = Path(state["csv_path"]).read_bytes()
    verdict = critique(
        state["question"],
        state.get("plan") or [],
        state.get("results") or [],
        state.get("draft_findings") or "",
        state.get("data_profile") or {},
        csv_bytes,
    )
    revision_round = int(state.get("revision_round") or 0)
    feedback = ""
    if verdict.decision == "revise":
        revision_round += 1
        feedback = json.dumps({"issues": verdict.issues, "checks": [check.model_dump() for check in verdict.checks]})
    trace, tokens = _trace_snapshot()
    return {
        "verdict": verdict.model_dump(),
        "revision_round": revision_round,
        "critique_feedback": feedback,
        "trace": trace,
        "tokens_used": tokens,
    }


def reporter_node(state: dict) -> dict:
    verdict = state.get("verdict") or None
    decision = (verdict or {}).get("decision")
    force_low = bool(state.get("aborted") or decision == "revise")
    report = write_report(
        state.get("question", ""),
        state.get("draft_findings") or "",
        state.get("results") or [],
        verdict,
        force_low=force_low,
        abort_reason=state.get("abort_reason") or "",
    )
    trace, tokens = _trace_snapshot()
    text = render_report(report, {**state, "verdict": verdict})
    log_run(
        {
            "run_id": state.get("run_id") or uuid.uuid4().hex,
            "question": state.get("question", ""),
            "mode": state.get("mode", ""),
            "revision_round": state.get("revision_round") or 0,
            "confidence": report.confidence,
            "final_report": text,
            "tokens": tokens,
            "latency_ms": (time.time() - float(state.get("started_at") or time.time())) * 1000,
        }
    )
    return {
        "final_report": text,
        "report": report.model_dump(),
        "confidence": report.confidence,
        "low_confidence_forced": force_low,
        "trace": trace,
        "tokens_used": tokens,
    }


def route_after_profiler(state: dict) -> str:
    if state.get("aborted"):
        return "reporter"
    return "planner"


def route_after_planner(state: dict) -> str:
    if state.get("aborted") or not state.get("plan"):
        return "reporter"
    return "executor"


def route_after_executor(state: dict) -> str:
    if state.get("aborted"):
        return "reporter"
    plan = state.get("plan") or []
    if int(state.get("current_step_index") or 0) < len(plan):
        return "executor"
    if state.get("mode") == "full":
        return "critic"
    return "reporter"


def route_after_critic(state: dict) -> str:
    if state.get("aborted"):
        return "reporter"
    verdict = state.get("verdict") or {}
    settings = get_settings()
    if verdict.get("decision") == "revise" and int(state.get("revision_round") or 0) < settings.max_revision_rounds:
        return "planner"
    return "reporter"


def build_graph():
    graph = StateGraph(AgentState)
    graph.add_node("profiler", profiler_node)
    graph.add_node("planner", planner_node)
    graph.add_node("executor", executor_node)
    graph.add_node("critic", critic_node)
    graph.add_node("reporter", reporter_node)
    graph.add_edge(START, "profiler")
    graph.add_conditional_edges(
        "profiler",
        route_after_profiler,
        {"planner": "planner", "reporter": "reporter"},
    )
    graph.add_conditional_edges(
        "planner",
        route_after_planner,
        {"executor": "executor", "reporter": "reporter"},
    )
    graph.add_conditional_edges(
        "executor",
        route_after_executor,
        {"executor": "executor", "critic": "critic", "reporter": "reporter"},
    )
    graph.add_conditional_edges(
        "critic",
        route_after_critic,
        {"planner": "planner", "reporter": "reporter"},
    )
    graph.add_edge("reporter", END)
    return graph.compile()


def iter_analysis(question: str, csv_path: str, mode: Mode = "full") -> Iterator[tuple[str, dict]]:
    """Yield `(node_name, full_state)` after each node so the CLI and UI can stream."""
    state = initial_state(question, csv_path, mode)
    compiled = build_graph()
    with bind_run(state["run_id"]), collect_traces() as records:
        latest = dict(state)
        for update in compiled.stream(state, stream_mode="updates", config={"recursion_limit": 80}):
            for node, patch in update.items():
                if patch:
                    latest.update(patch)
                latest["trace"] = list(records)
                latest["tokens_used"] = _token_sum(records)
                yield node, dict(latest)


def run_analysis(question: str, csv_path: str, mode: Mode = "full") -> dict:
    latest = initial_state(question, csv_path, mode)
    for _, latest in iter_analysis(question, csv_path, mode):
        pass
    return latest
