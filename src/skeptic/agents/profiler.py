"""Build a data profile without a model.

The planner only sees this summary, not the raw file. A wrong dtype or a
hidden duplicate count is how analytics hallucinations start, so the profile
is computed here in ordinary pandas and then reused in every prompt.
"""

from __future__ import annotations

import math
from pathlib import Path

import pandas as pd


def _jsonify(value: object) -> object:
    if isinstance(value, dict):
        return {str(key): _jsonify(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonify(item) for item in value]
    if isinstance(value, float) and (math.isnan(value) or math.isinf(value)):
        return None
    if hasattr(value, "item"):
        try:
            return _jsonify(value.item())  # type: ignore[union-attr]
        except (ValueError, AttributeError):
            return str(value)
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


def _looks_like_dates(series: pd.Series) -> bool:
    if pd.api.types.is_datetime64_any_dtype(series):
        return True
    if not (pd.api.types.is_object_dtype(series) or pd.api.types.is_string_dtype(series)):
        return False
    parsed = pd.to_datetime(series, format="mixed", errors="coerce")
    observed = series.notna().sum()
    if observed == 0:
        return False
    return float(parsed.notna().sum()) / float(observed) >= 0.6


def profile_dataframe(df: pd.DataFrame) -> dict:
    numeric = df.select_dtypes(include="number")
    describe = numeric.describe().to_dict() if not numeric.empty else {}
    sample = df.head(5).copy()
    for column in sample.columns:
        sample[column] = sample[column].map(lambda value: "" if pd.isna(value) else str(value))
    duplicate_order_ids = None
    if "order_id" in df.columns:
        duplicate_order_ids = int(df["order_id"].duplicated().sum())
    return {
        "shape": {"rows": int(df.shape[0]), "columns": int(df.shape[1])},
        "columns": [str(column) for column in df.columns],
        "dtypes": {str(column): str(dtype) for column, dtype in df.dtypes.items()},
        "null_counts": {str(column): int(df[column].isna().sum()) for column in df.columns},
        "duplicate_rows": int(df.duplicated().sum()),
        "duplicate_order_ids": duplicate_order_ids,
        "numeric_describe": _jsonify(describe),
        "sample_rows": sample.to_dict(orient="records"),
        "date_columns": [str(column) for column in df.columns if _looks_like_dates(df[column])],
    }


def profile_csv(path: str | Path) -> dict:
    frame = pd.read_csv(path)
    profile = profile_dataframe(frame)
    profile["source"] = str(path)
    return profile
