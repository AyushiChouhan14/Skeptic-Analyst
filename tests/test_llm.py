import json

import pytest

from skeptic.llm import FakeLLM, call_llm, use_llm
from skeptic.state import CodeResponse
from skeptic.tracing import list_calls


def test_validation_retries_then_accepts(monkeypatch):
    monkeypatch.setenv("LLM_VALIDATION_RETRIES", "2")
    replies = iter(["not json", "still bad", json.dumps({"code": "print(1)", "rationale": "ok"})])

    def flaky(messages, response_model=None, temperature=0.2):
        return next(replies)

    with use_llm(flaky):
        parsed = call_llm([{"role": "user", "content": "write code"}], response_model=CodeResponse)
    assert parsed.code == "print(1)"
    assert len(list_calls()) == 3


def test_validation_gives_up(monkeypatch):
    monkeypatch.setenv("LLM_VALIDATION_RETRIES", "1")

    def always_bad(messages, response_model=None, temperature=0.2):
        return "nope"

    with use_llm(always_bad), pytest.raises(ValueError):
        call_llm([{"role": "user", "content": "write code"}], response_model=CodeResponse)


def test_fake_llm_queue_returns_a_model():
    fake = FakeLLM([{"code": "print(2)", "rationale": "queued"}])
    with use_llm(fake):
        parsed = call_llm([{"role": "user", "content": "go"}], response_model=CodeResponse)
    assert isinstance(parsed, CodeResponse)
    assert parsed.code == "print(2)"
    assert fake.calls[0]["response_model"] is CodeResponse
