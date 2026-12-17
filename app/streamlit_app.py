"""Streamlit UI: upload a CSV, watch each agent step, read the report.

Run with `streamlit run app/streamlit_app.py`. Scripted mode is the default
when no API key is configured so the demo still executes real sandbox code.
"""

from __future__ import annotations

import json
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from skeptic.charts import overview_chart  # noqa: E402
from skeptic.config import get_settings  # noqa: E402


def demo_csv_paths() -> list[Path]:
    folder = ROOT / "benchmark" / "datasets"
    paths = sorted(folder.glob("ds_*.csv"))
    if paths:
        return paths
    from benchmark.generate_datasets import generate

    generate(folder)
    return sorted(folder.glob("ds_*.csv"))


def known_causes() -> dict[str, dict]:
    path = ROOT / "benchmark" / "datasets" / "answers.json"
    if not path.exists():
        demo_csv_paths()
    if not path.exists():
        return {}
    rows = json.loads(path.read_text(encoding="utf-8"))
    return {row["file"]: row for row in rows}


def main() -> None:
    import pandas as pd
    import streamlit as st

    from skeptic.graph import iter_analysis
    from skeptic.llm import use_llm
    from skeptic.scripted import ScriptedLLM

    st.set_page_config(page_title="Skeptic Analyst", layout="wide")
    st.title("Skeptic Analyst")
    st.caption("One agent writes the analysis. A second agent tries to prove it wrong.")

    settings = get_settings()
    with st.sidebar:
        st.warning(
            "Profiles, code, and sandbox output are sent to the model provider when a live "
            "model is selected. Do not upload sensitive data. The scripted demo stays on this machine."
        )
        mode = st.selectbox(
            "Configuration",
            ["full", "planner", "executor"],
            format_func=lambda value: {
                "full": "C — planner, executor, critic",
                "planner": "B — planner and executor",
                "executor": "A — executor only",
            }[value],
        )
        scripted = st.checkbox(
            "Scripted demo (no API key)",
            value=not settings.has_api_key,
            help="Runs the real sandbox with a fixed plan and fixed checks.",
        )
        token_box = st.empty()
        time_box = st.empty()
        round_box = st.empty()

    demos = demo_csv_paths()
    demo_labels = [path.name for path in demos]
    uploaded = st.file_uploader("CSV", type=["csv"])
    selected = st.selectbox("Or a demo dataset", demo_labels) if demo_labels else None
    question = st.text_area(
        "Question",
        value="Why did the numbers change? Name the region or product, the month, and whether it is real.",
    )
    show_cause = st.checkbox("After the run, show the known cause for this demo dataset")

    if not st.button("Run analysis", type="primary"):
        return
    if not question.strip():
        st.error("Enter a question.")
        return
    if scripted is False and not settings.has_api_key:
        st.error("Add GROQ_API_KEY or GEMINI_API_KEY, or turn on the scripted demo.")
        return

    if uploaded is not None:
        handle = tempfile.NamedTemporaryFile(prefix="skeptic-", suffix=".csv", delete=False)
        handle.write(uploaded.getvalue())
        handle.close()
        csv_path = Path(handle.name)
        cause = None
    elif selected:
        csv_path = ROOT / "benchmark" / "datasets" / selected
        cause = known_causes().get(selected)
    else:
        st.error("Upload a CSV or generate the demo datasets.")
        return

    frame = pd.read_csv(csv_path)
    started = time.perf_counter()
    status = st.status("Running the graph…", expanded=True)
    final: dict = {}

    def _consume() -> None:
        nonlocal final
        for node, snapshot in iter_analysis(question.strip(), str(csv_path), mode):
            final = snapshot
            st.write(f"**{node}**")
            if node == "profiler":
                shape = (snapshot.get("data_profile") or {}).get("shape") or {}
                st.write(f"{shape.get('rows')} rows, {shape.get('columns')} columns.")
            elif node == "planner":
                for step in snapshot.get("plan") or []:
                    st.write(f"{step['id']}. {step['goal']}")
            elif node == "executor":
                result = (snapshot.get("results") or [None])[-1] or {}
                with st.expander(f"Step {result.get('step_id')} code", expanded=False):
                    st.code(result.get("code") or "", language="python")
                    st.code(result.get("stdout") or "(no stdout)")
                    if result.get("error"):
                        st.error(result["error"])
            elif node == "critic":
                verdict = snapshot.get("verdict") or {}
                st.write(f"Decision: {verdict.get('decision')} · round {snapshot.get('revision_round')}")
                for check in verdict.get("checks") or []:
                    st.write(f"- passed={check.get('passed')}: {check.get('description')}")
                    st.caption(check.get("evidence") or "")

    with status:
        if scripted:
            with use_llm(ScriptedLLM()):
                _consume()
        else:
            _consume()
        status.update(label="Finished", state="complete")

    elapsed = time.perf_counter() - started
    token_box.metric("Tokens", int(final.get("tokens_used") or 0))
    time_box.metric("Seconds", f"{elapsed:.1f}")
    round_box.metric("Revision rounds", int(final.get("revision_round") or 0))

    st.subheader("Report")
    if scripted:
        st.info("Scripted demo. The sandbox ran. The sentences were not written by a live model.")
    st.markdown(final.get("final_report") or "_No report._")
    chart = overview_chart(frame)
    if chart is not None:
        st.plotly_chart(chart, use_container_width=True)
    if show_cause and cause:
        st.subheader("Known cause in this synthetic file")
        st.write(cause["plain_explanation"])
    elif show_cause and uploaded is not None:
        st.caption("Uploaded files do not have a stored answer key.")


if __name__ == "__main__":
    main()
