from skeptic.config import get_settings


def test_settings_follow_the_environment(monkeypatch):
    monkeypatch.setenv("MODEL_NAME", "ollama/llama3.1")
    monkeypatch.setenv("MAX_REVISION_ROUNDS", "2")
    monkeypatch.setenv("SANDBOX_MODE", "docker")
    settings = get_settings()
    assert settings.model_name == "ollama/llama3.1"
    assert settings.max_revision_rounds == 2
    assert settings.sandbox_mode == "docker"
    assert settings.has_api_key is False
