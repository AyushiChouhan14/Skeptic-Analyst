"""One overview chart so the UI has a figure even when the model writes no plot.

The chart is computed from the CSV in the app process. It is not evidence.
The report text is only allowed to use numbers that came back from the sandbox.
"""

from __future__ import annotations

import pandas as pd


def overview_chart(df: pd.DataFrame):
    import plotly.express as px

    if "date" not in df.columns:
        return None
    frame = df.copy()
    frame["date"] = pd.to_datetime(frame["date"], format="mixed", errors="coerce")
    value_column = "units" if "units" in frame.columns else None
    if value_column is None:
        return None
    frame[value_column] = pd.to_numeric(frame[value_column], errors="coerce")
    y_column = value_column
    if "price" in frame.columns:
        frame["price"] = pd.to_numeric(frame["price"], errors="coerce")
        frame["revenue"] = frame[value_column] * frame["price"]
        y_column = "revenue"
    frame = frame.dropna(subset=["date", y_column])
    if frame.empty:
        return None
    frame["month"] = frame["date"].dt.to_period("M").astype(str)
    group_columns = ["month"]
    color = "region" if "region" in frame.columns else None
    if color:
        group_columns.append(color)
    grouped = frame.groupby(group_columns, dropna=False)[y_column].sum().reset_index()
    return px.bar(grouped, x="month", y=y_column, color=color, title=f"{y_column} by month")
