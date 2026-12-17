"""The only module allowed to talk to a model provider.

Validation retries live here so every agent gets the same behavior: bad JSON
comes back to the model with the Pydantic error, then we give up. Tests inject
a callable with `use_llm` and never hit the network.
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any

from pydantic import BaseModel, ValidationError

from skeptic.config import get_settings
from skeptic.tracing import log_call

LLMFn = Callable[[list[dict[str, str]], type[BaseModel] | None, float], Any]
_llm_override: ContextVar[LLMFn | None] = ContextVar("skeptic_llm_override", default=None)


class FakeLLM:
    """Queue of canned responses. Each call pops one.

    Return a dict, a JSON string, or a BaseModel instance. Strings go through
    the same validation retry path as a real provider.
    """

    def __init__(self, responses: list[Any]) -> None:
        self._responses = list(responses)
        self.calls: list[dict[str, Any]] = []

    def __call__(
        self,
        messages: list[dict[str, str]],
        response_model: type[BaseModel] | None = None,
        temperature: float = 0.2,
    ) -> Any:
        self.calls.append({"messages": messages, "response_model": response_model})
        if not self._responses:
            raise RuntimeError("FakeLLM ran out of scripted responses")
        return self._responses.pop(0)


@contextmanager
def use_llm(fn: LLMFn) -> Iterator[LLMFn]:
    token = _llm_override.set(fn)
    try:
        yield fn
    finally:
        _llm_override.reset(token)


def extract_json_object(text: str) -> str:
    """Drop markdown fences so Pydantic sees the object. The schema check is still Pydantic."""
    stripped = text.strip()
    if stripped.startswith("```"):
        first_newline = stripped.find("\n")
        if first_newline != -1:
            stripped = stripped[first_newline + 1 :]
        if stripped.endswith("```"):
            stripped = stripped[:-3]
    stripped = stripped.strip()
    start = stripped.find("{")
    end = stripped.rfind("}")
    if start >= 0 and end > start:
        return stripped[start : end + 1]
    return stripped


def _estimate_tokens(text: str) -> int:
    return max(1, len(text) // 4)


def _schema_instruction(model: type[BaseModel]) -> str:
    schema = json.dumps(model.model_json_schema())
    return f"Reply with one JSON object that matches this schema. Do not wrap it in markdown.\n{schema}"


def _record(model_name: str, messages: list[dict[str, str]], raw: str, usage: tuple[int, int], started: float) -> None:
    log_call(
        {
            "model": model_name,
            "prompt": json.dumps(messages),
            "response": raw,
            "input_tokens": usage[0],
            "output_tokens": usage[1],
            "latency_ms": (time.perf_counter() - started) * 1000,
            # Free-tier prices move around. Record zero until a price table is configured.
            "cost": 0.0,
        }
    )


def _provider_complete(
    messages: list[dict[str, str]],
    temperature: float,
    model_name: str,
    json_mode: bool,
) -> tuple[str, tuple[int, int]]:
    import litellm

    kwargs: dict[str, Any] = {
        "model": model_name,
        "messages": messages,
        "temperature": temperature,
    }
    if json_mode:
        kwargs["response_format"] = {"type": "json_object"}
    response = litellm.completion(**kwargs)
    text = response.choices[0].message.content or ""
    usage = response.usage
    prompt_tokens = int(getattr(usage, "prompt_tokens", 0) or 0)
    completion_tokens = int(getattr(usage, "completion_tokens", 0) or 0)
    return text, (prompt_tokens, completion_tokens)


def _coerce(
    result: Any,
    response_model: type[BaseModel] | None,
) -> tuple[Any, str]:
    """Turn one model reply into `(parsed, raw_text)` or raise ValidationError."""
    if response_model is None:
        text = result if isinstance(result, str) else json.dumps(result)
        return result, text
    if isinstance(result, response_model):
        return result, result.model_dump_json()
    if isinstance(result, dict):
        parsed = response_model.model_validate(result)
        return parsed, json.dumps(result)
    text = result if isinstance(result, str) else json.dumps(result)
    parsed = response_model.model_validate_json(extract_json_object(text))
    return parsed, text


def call_llm(
    messages: list[dict[str, str]],
    response_model: type[BaseModel] | None = None,
    temperature: float | None = None,
) -> Any:
    """Call the configured model. With `response_model`, validate and retry on schema errors."""
    settings = get_settings()
    temperature = settings.temperature if temperature is None else temperature
    override = _llm_override.get()
    model_name = "fake" if override is not None else settings.model_name
    working = [dict(message) for message in messages]
    if response_model is not None and override is None:
        working.append({"role": "user", "content": _schema_instruction(response_model)})

    attempts = 1
    if response_model is not None:
        attempts += settings.llm_validation_retries

    last_error: Exception | None = None
    for _ in range(attempts):
        started = time.perf_counter()
        if override is not None:
            result = override(working, response_model, temperature)
            raw_preview = result if isinstance(result, str) else json.dumps(result, default=str)
            usage = (_estimate_tokens(json.dumps(working)), _estimate_tokens(raw_preview))
        else:
            result, usage = _provider_complete(
                working,
                temperature,
                settings.model_name,
                json_mode=response_model is not None,
            )
        try:
            parsed, raw = _coerce(result, response_model)
        except (ValidationError, json.JSONDecodeError) as exc:
            raw = result if isinstance(result, str) else json.dumps(result, default=str)
            _record(model_name, working, raw, usage, started)
            last_error = exc
            if response_model is None:
                raise
            working.append({"role": "assistant", "content": raw})
            working.append(
                {
                    "role": "user",
                    "content": ("That response failed validation. Reply with JSON only.\n" + str(exc)[:2000]),
                }
            )
            continue
        _record(model_name, working, raw, usage, started)
        return parsed

    raise ValueError(f"LLM output failed validation after {attempts} attempts: {last_error}")
