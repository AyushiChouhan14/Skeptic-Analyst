"""Runtime settings, read when called so tests can change the environment.

Budgets and retry caps live here so agent code never hides a magic number.
API keys are read from the environment and are never passed into the sandbox.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

from dotenv import load_dotenv


@dataclass(frozen=True)
class Settings:
    model_name: str
    groq_api_key: str
    gemini_api_key: str
    sandbox_mode: str
    max_step_retries: int
    max_revision_rounds: int
    max_tokens_per_run: int
    max_wall_clock_seconds: int
    llm_validation_retries: int
    sandbox_timeout_seconds: int
    sandbox_memory: str
    sandbox_cpus: str
    sandbox_pids_limit: int
    trace_db_path: str
    temperature: float
    docker_image: str

    @property
    def has_api_key(self) -> bool:
        return bool(self.groq_api_key or self.gemini_api_key)


def get_settings() -> Settings:
    """Load settings. Existing environment variables win over a `.env` file."""
    load_dotenv(override=False)
    return Settings(
        model_name=os.getenv("MODEL_NAME", "groq/llama-3.3-70b-versatile"),
        groq_api_key=os.getenv("GROQ_API_KEY", ""),
        gemini_api_key=os.getenv("GEMINI_API_KEY", ""),
        sandbox_mode=os.getenv("SANDBOX_MODE", "local"),
        max_step_retries=int(os.getenv("MAX_STEP_RETRIES", "3")),
        max_revision_rounds=int(os.getenv("MAX_REVISION_ROUNDS", "3")),
        max_tokens_per_run=int(os.getenv("MAX_TOKENS_PER_RUN", "80000")),
        max_wall_clock_seconds=int(os.getenv("MAX_WALL_CLOCK_SECONDS", "300")),
        llm_validation_retries=int(os.getenv("LLM_VALIDATION_RETRIES", "2")),
        sandbox_timeout_seconds=int(os.getenv("SANDBOX_TIMEOUT_SECONDS", "30")),
        sandbox_memory=os.getenv("SANDBOX_MEMORY", "512m"),
        sandbox_cpus=os.getenv("SANDBOX_CPUS", "1"),
        sandbox_pids_limit=int(os.getenv("SANDBOX_PIDS_LIMIT", "128")),
        trace_db_path=os.getenv("TRACE_DB_PATH", "data/traces.sqlite"),
        temperature=float(os.getenv("LLM_TEMPERATURE", "0.2")),
        docker_image=os.getenv("SANDBOX_IMAGE", "analyst-sandbox"),
    )
