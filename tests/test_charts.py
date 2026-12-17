import pandas as pd

from skeptic.charts import overview_chart


def test_overview_chart_uses_revenue_when_price_exists():
    frame = pd.DataFrame(
        {
            "date": ["2024-01-01", "2024-02-01"],
            "region": ["North", "West"],
            "units": [10, 4],
            "price": [20, 35],
        }
    )
    figure = overview_chart(frame)
    assert figure is not None
    assert figure.layout.title.text == "revenue by month"


def test_overview_chart_returns_none_without_dates():
    frame = pd.DataFrame({"units": [1]})
    assert overview_chart(frame) is None
