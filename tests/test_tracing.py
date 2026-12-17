from skeptic.tracing import list_calls, log_call, log_run


def test_calls_and_runs_are_stored(tmp_path, monkeypatch):
    db = tmp_path / "trace.sqlite"
    monkeypatch.setenv("TRACE_DB_PATH", str(db))
    log_call(
        {
            "run_id": "run-1",
            "model": "fake",
            "prompt": "[]",
            "response": "{}",
            "input_tokens": 3,
            "output_tokens": 4,
            "latency_ms": 1.5,
            "cost": 0,
        }
    )
    log_run(
        {
            "run_id": "run-1",
            "question": "why",
            "mode": "full",
            "revision_round": 1,
            "confidence": "low",
            "final_report": "answer",
            "tokens": 7,
            "latency_ms": 10,
        }
    )
    rows = list_calls(str(db))
    assert rows[0]["input_tokens"] == 3
    assert rows[0]["output_tokens"] == 4
    assert rows[0]["cost"] == 0
