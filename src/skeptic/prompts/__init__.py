"""Load agent instructions from markdown so prompts stay reviewable."""

from pathlib import Path


def load_prompt(name: str) -> str:
    path = Path(__file__).resolve().parent / name
    return path.read_text(encoding="utf-8")
