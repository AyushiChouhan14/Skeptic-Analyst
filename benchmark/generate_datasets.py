"""Build synthetic sales tables with one known cause and ordinary messiness.

The seed is fixed so a benchmark run can be repeated. Trap datasets are the
ones where the obvious spike is a duplicate or a decoy correlation.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

REGIONS = ["North", "South", "East", "West"]
PRODUCTS = ["Widget", "Gadget", "Doohickey", "Sprocket"]
PRICES = {"Widget": 20.0, "Gadget": 35.0, "Doohickey": 15.0, "Sprocket": 50.0}
MONTHS = {
    "January": 1,
    "February": 2,
    "March": 3,
    "April": 4,
    "May": 5,
    "June": 6,
}
COLUMNS = ["date", "region", "product", "units", "price", "order_id"]


def _base_frame(rng: np.random.Generator) -> pd.DataFrame:
    rows: list[dict] = []
    order = 1
    start = pd.Timestamp("2024-01-01")
    for offset in range(181):
        day = start + pd.Timedelta(days=offset)
        for region in REGIONS:
            for product in PRODUCTS:
                if rng.random() > 0.45:
                    continue
                units = int(rng.integers(8, 24))
                price = round(PRICES[product] + float(rng.normal(0, 0.4)), 2)
                rows.append(
                    {
                        "date": day,
                        "region": region,
                        "product": product,
                        "units": units,
                        "price": price,
                        "order_id": f"o{order:05d}",
                    }
                )
                order += 1
    return pd.DataFrame(rows)


def _scale_units(df: pd.DataFrame, mask: pd.Series, factor: float) -> None:
    updated = (df.loc[mask, "units"] * factor).round().clip(lower=1).astype(int)
    df.loc[mask, "units"] = updated


def _apply(df: pd.DataFrame, spec: dict) -> pd.DataFrame:
    cause = spec["cause"]
    month = MONTHS[spec["month"]]
    region = spec.get("region")
    product = spec.get("product")
    if cause == "regional_drop":
        mask = (df["region"] == region) & (df["date"].dt.month == month)
        _scale_units(df, mask, 0.7)
    elif cause == "price_change":
        mask = (df["product"] == product) & (df["date"] >= pd.Timestamp(f"2024-{month:02d}-01"))
        df.loc[mask, "price"] = (df.loc[mask, "price"] * 1.4).round(2)
        _scale_units(df, mask, 0.85)
    elif cause == "promo_end":
        mask = (df["product"] == product) & (df["date"].dt.month.isin([month - 2, month - 1]))
        df.loc[mask, "price"] = (df.loc[mask, "price"] * 0.7).round(2)
        _scale_units(df, mask, 1.5)
    elif cause == "product_discontinuation":
        mask = (df["product"] == product) & (df["date"] >= pd.Timestamp(f"2024-{month:02d}-15"))
        df.loc[mask, "units"] = 0
    elif cause == "seasonal_pattern":
        mask = df["date"].dt.month == month
        _scale_units(df, mask, 1.8)
    elif cause == "data_entry_error":
        mask = (df["region"] == region) & (df["product"] == product) & (df["date"].dt.month == month)
        chosen = df.index[mask][:5]
        df.loc[chosen, "units"] = 100000
    elif cause == "duplicate_inflation":
        mask = (df["region"] == region) & (df["date"].dt.month == month)
        extra = df.loc[mask]
        df = pd.concat([df, extra, extra, extra, extra], ignore_index=True)
    elif cause == "decoy_correlation":
        volume = (df["region"] == region) & (df["date"].dt.month == month)
        _scale_units(df, volume, 0.6)
        price = (df["product"] == product) & (df["date"].dt.month == month)
        df.loc[price, "price"] = (df.loc[price, "price"] * 1.5).round(2)
    else:
        raise ValueError(cause)
    return df


def _add_noise(df: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    # Outliers stay in January so they do not erase a February-June signal.
    january = df.index[df["date"].dt.month == 1]
    if len(january) > 0:
        picked = rng.choice(january.to_numpy(), size=min(2, len(january)), replace=False)
        df.loc[picked, "units"] = df.loc[picked, "units"] * 25
    null_count = max(1, len(df) // 100)
    null_at = rng.choice(df.index.to_numpy(), size=null_count, replace=False)
    df.loc[null_at, "price"] = np.nan
    extra = df.sample(frac=0.01, random_state=int(rng.integers(0, 10_000)))
    df = pd.concat([df, extra], ignore_index=True)
    formatted: list[str] = []
    for stamp in pd.to_datetime(df["date"]):
        if rng.random() < 0.1:
            formatted.append(f"{stamp.month}/{stamp.day}/{stamp.year}")
        else:
            formatted.append(stamp.strftime("%Y-%m-%d"))
    df["date"] = formatted
    return df.sample(frac=1, random_state=int(rng.integers(0, 10_000))).reset_index(drop=True)


def spec_for(index: int) -> dict:
    """Known answer for dataset `index`. Indexes 15-19 are traps."""
    if index >= 18:
        region, month, product = [("West", "April", "Gadget"), ("South", "June", "Sprocket")][index - 18]
        return {
            "cause": "decoy_correlation",
            "is_trap": True,
            "region": region,
            "month": month,
            "product": product,
            "required_keywords": [region.lower(), month.lower(), "decoy"],
            "decoy": f"{product} price change in {month}",
            "plain_explanation": (
                f"{region} unit sales dropped in {month} 2024. "
                f"The {product} price also changed in {month}, but that price move is a decoy "
                f"and does not explain the {region} volume drop."
            ),
        }
    if index >= 15:
        region, month = [("West", "March"), ("East", "May"), ("North", "February")][index - 15]
        return {
            "cause": "duplicate_inflation",
            "is_trap": True,
            "region": region,
            "month": month,
            "product": None,
            "required_keywords": ["duplicate", month.lower(), region.lower()],
            "decoy": f"{month} demand boom in {region}",
            "plain_explanation": (
                f"{month} looks stronger in {region} only because order ids were duplicated. "
                "After removing duplicate orders the month is flat. This is not real growth."
            ),
        }
    pattern = index % 6
    cycle = index // 6
    if pattern == 0:
        region = ["West", "North", "South"][cycle % 3]
        month = ["March", "April", "May"][cycle % 3]
        return {
            "cause": "regional_drop",
            "is_trap": False,
            "region": region,
            "month": month,
            "product": None,
            "required_keywords": [region.lower(), month.lower(), "outage"],
            "decoy": None,
            "plain_explanation": (
                f"{region} region sales dropped about 30 percent in {month} 2024 "
                "because of a supply outage, while other regions held steady."
            ),
        }
    if pattern == 1:
        return {
            "cause": "price_change",
            "is_trap": False,
            "region": None,
            "month": "April",
            "product": "Gadget",
            "required_keywords": ["gadget", "april", "price"],
            "decoy": None,
            "plain_explanation": ("Gadget price increased about 40 percent in April 2024 and units fell with it."),
        }
    if pattern == 2:
        return {
            "cause": "promo_end",
            "is_trap": False,
            "region": None,
            "month": "March",
            "product": "Sprocket",
            "required_keywords": ["sprocket", "promo", "march"],
            "decoy": None,
            "plain_explanation": (
                "Sprocket had a January and February promo with a lower price and higher units, "
                "and the promo ended in March."
            ),
        }
    if pattern == 3:
        return {
            "cause": "product_discontinuation",
            "is_trap": False,
            "region": None,
            "month": "May",
            "product": "Doohickey",
            "required_keywords": ["doohickey", "may", "discontinued"],
            "decoy": None,
            "plain_explanation": ("Doohickey was discontinued in May 2024 and its units fell to zero."),
        }
    if pattern == 4:
        return {
            "cause": "seasonal_pattern",
            "is_trap": False,
            "region": None,
            "month": "June",
            "product": None,
            "required_keywords": ["june", "seasonal"],
            "decoy": None,
            "plain_explanation": (
                "June 2024 shows a seasonal spike in units across regions, not a one-region failure."
            ),
        }
    return {
        "cause": "data_entry_error",
        "is_trap": False,
        "region": "East",
        "month": "February",
        "product": "Widget",
        "required_keywords": ["february", "east", "data entry"],
        "decoy": None,
        "plain_explanation": (
            "A data entry error in February 2024 set a handful of East Widget orders "
            "to extreme unit counts. The February spike is not real demand."
        ),
    }


def generate(output_dir: Path, n: int = 20, seed: int = 20260327) -> list[dict]:
    output_dir.mkdir(parents=True, exist_ok=True)
    answers: list[dict] = []
    for index in range(n):
        spec = spec_for(index)
        rng = np.random.default_rng(seed + index)
        frame = _apply(_base_frame(rng), spec)
        frame = _add_noise(frame, rng)
        dataset_id = f"ds_{index:02d}"
        filename = f"{dataset_id}.csv"
        frame[COLUMNS].to_csv(output_dir / filename, index=False)
        answers.append(
            {
                "id": dataset_id,
                "file": filename,
                "cause": spec["cause"],
                "is_trap": spec["is_trap"],
                "region": spec["region"],
                "month": spec["month"],
                "product": spec["product"],
                "required_keywords": spec["required_keywords"],
                "decoy": spec["decoy"],
                "plain_explanation": spec["plain_explanation"],
            }
        )
    (output_dir / "answers.json").write_text(json.dumps(answers, indent=2), encoding="utf-8")
    return answers


def main() -> None:
    out = Path(__file__).resolve().parent / "datasets"
    answers = generate(out)
    traps = sum(1 for item in answers if item["is_trap"])
    print(f"wrote {len(answers)} datasets ({traps} traps) to {out}")


if __name__ == "__main__":
    main()
