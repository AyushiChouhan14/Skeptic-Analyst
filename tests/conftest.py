"""Keep every test on the local sandbox and off the network."""

from __future__ import annotations

import pytest

SAMPLE_CSV = """date,region,product,units,price,order_id
2024-01-05,North,Widget,10,20,a1
2024-01-06,South,Widget,12,20,a2
2024-01-07,East,Gadget,9,35,a3
2024-01-08,West,Gadget,11,35,a4
2024-01-09,North,Sprocket,6,50,a9
2024-02-05,North,Widget,10,20,a5
2024-02-06,South,Widget,8,20,a6
2024-02-07,East,Gadget,9,35,a7
2024-02-08,West,Gadget,4,35,a8
2024-02-09,West,Doohickey,5,15,a10
2024-02-10,South,Doohickey,7,15,a11
2024-02-11,East,Sprocket,6,50,a12
"""


@pytest.fixture(autouse=True)
def isolated_runtime(tmp_path, monkeypatch):
    monkeypatch.setenv("SANDBOX_MODE", "local")
    monkeypatch.setenv("TRACE_DB_PATH", str(tmp_path / "traces.sqlite"))
    monkeypatch.setenv("SKEPTIC_ARTIFACT_DIR", str(tmp_path / "artifacts"))
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("SKEPTIC_SCRIPTED", raising=False)


@pytest.fixture
def sales_csv(tmp_path):
    path = tmp_path / "sales.csv"
    path.write_text(SAMPLE_CSV, encoding="utf-8")
    return path
