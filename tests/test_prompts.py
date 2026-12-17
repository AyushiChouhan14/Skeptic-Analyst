from pathlib import Path

from skeptic.prompts import load_prompt

ROOT = Path(__file__).resolve().parents[1]


def test_prompt_files_exist_and_load():
    for name in ("planner.md", "executor.md", "critic.md", "reporter.md"):
        text = load_prompt(name)
        assert "JSON" in text
        assert (ROOT / "src" / "skeptic" / "prompts" / name).is_file()
