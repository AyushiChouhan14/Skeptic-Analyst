from skeptic.agents.critic import critique
from skeptic.graph import run_analysis
from skeptic.llm import use_llm
from skeptic.scripted import ScriptedLLM
from skeptic.state import PlanStep


def test_revision_cap_stops_at_three_and_reports_low_confidence(sales_csv, monkeypatch):
    monkeypatch.setenv("MAX_REVISION_ROUNDS", "3")
    model = ScriptedLLM(always_revise=True, n_steps=1)
    with use_llm(model):
        final = run_analysis("Why did sales change?", str(sales_csv), mode="full")
    assert model.calls.count("Plan") == 3
    assert model.calls.count("Report") == 1
    assert final["revision_round"] == 3
    assert final["verdict"]["decision"] == "revise"
    assert final["confidence"] == "low"
    assert "low" in final["final_report"].lower()


def test_accept_path_runs_the_sandbox_and_stops(sales_csv):
    model = ScriptedLLM()
    with use_llm(model):
        final = run_analysis("Why did sales change?", str(sales_csv), mode="full")
    assert final["verdict"]["decision"] == "accept"
    assert final["revision_round"] == 0
    assert final["confidence"] == "medium"
    assert "findings" in final["results"][0]["stdout"]
    assert all(check["passed"] is True for check in final["verdict"]["checks"])
    assert "Verdict" in model.calls
    assert model.calls.count("Plan") == 1


def test_executor_retries_a_failing_script_then_succeeds(sales_csv):
    model = ScriptedLLM(fail_once=True, n_steps=1)
    with use_llm(model):
        final = run_analysis("Why did sales change?", str(sales_csv), mode="executor")
    assert model.calls.count("CodeResponse") == 2
    assert "Plan" not in model.calls
    assert "Verdict" not in model.calls
    assert final["results"][0]["error"] is None
    assert "findings" in final["results"][0]["stdout"]


def test_planner_mode_skips_the_critic(sales_csv):
    model = ScriptedLLM()
    with use_llm(model):
        final = run_analysis("Why did sales change?", str(sales_csv), mode="planner")
    assert "Verdict" not in model.calls
    assert final["final_report"]
    assert final["verdict"] is None


def test_failed_check_overrides_an_accept(sales_csv):
    model = ScriptedLLM(force_failed_check=True)
    plan = [PlanStep(id=1, goal="Count", expected_output="rows").model_dump()]
    with use_llm(model):
        verdict = critique(
            "Why did sales change?",
            plan,
            [],
            "draft",
            {},
            sales_csv.read_bytes(),
        )
    assert verdict.decision == "revise"
    assert any(check.passed is False for check in verdict.checks)
    assert any("do not reconcile" in check.evidence for check in verdict.checks)


def test_token_budget_aborts_before_planning(sales_csv, monkeypatch):
    monkeypatch.setenv("MAX_TOKENS_PER_RUN", "0")
    model = ScriptedLLM()
    with use_llm(model):
        final = run_analysis("Why did sales change?", str(sales_csv), mode="full")
    assert final["aborted"] is True
    assert final["confidence"] == "low"
    assert "Plan" not in model.calls
