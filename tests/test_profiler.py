import pandas as pd

from skeptic.agents.profiler import profile_csv, profile_dataframe


def test_profile_reports_shape_nulls_duplicates_and_dates(tmp_path):
    path = tmp_path / "messy.csv"
    path.write_text(
        "date,region,units,order_id\n"
        "2024-01-05,North,10,a1\n"
        "01/06/2024,North,12,a1\n"
        "2024-01-07,South,,a3\n"
        "2024-01-07,South,,a3\n",
        encoding="utf-8",
    )
    profile = profile_csv(path)
    assert profile["shape"] == {"rows": 4, "columns": 4}
    assert profile["null_counts"]["units"] == 2
    assert profile["duplicate_rows"] == 1
    assert profile["duplicate_order_ids"] == 2
    assert "date" in profile["date_columns"]
    assert len(profile["sample_rows"]) == 4
    assert profile["numeric_describe"]["units"]["count"] == 2


def test_profile_dataframe_skips_order_ids_when_absent():
    frame = pd.DataFrame({"units": [1, 2]})
    profile = profile_dataframe(frame)
    assert profile["duplicate_order_ids"] is None
    assert profile["date_columns"] == []
