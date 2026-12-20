"""Pure data analysis helpers used by the dashboard and unit tests."""

from __future__ import annotations

import pandas as pd


def latest_observation(data: pd.DataFrame) -> pd.Series | None:
    """Return the most recent non-missing observation, or None."""
    available = data.dropna(subset=["value"])
    if available.empty:
        return None
    return available.sort_values(["year", "country"], kind="stable").iloc[-1]


def summary_statistics(data: pd.DataFrame) -> pd.DataFrame:
    """Summarize non-missing values by country without imputing observations."""
    columns = [
        "country_code",
        "country",
        "n",
        "latest_year",
        "latest",
        "mean",
        "median",
        "min",
        "max",
        "stddev",
    ]
    if data.empty:
        return pd.DataFrame(columns=columns)

    available = data.dropna(subset=["value"])
    if available.empty:
        country_meta = data[["country_code", "country"]].drop_duplicates()
        for column in columns[2:]:
            country_meta[column] = pd.NA
        return country_meta[columns].reset_index(drop=True)

    records: list[dict[str, object]] = []
    for (country_code, country), group in available.groupby(
        ["country_code", "country"], sort=False, dropna=False
    ):
        latest = group.sort_values("year", kind="stable").iloc[-1]
        values = group["value"]
        records.append(
            {
                "country_code": country_code,
                "country": country,
                "n": int(values.count()),
                "latest_year": int(latest["year"]),
                "latest": float(latest["value"]),
                "mean": float(values.mean()),
                "median": float(values.median()),
                "min": float(values.min()),
                "max": float(values.max()),
                "stddev": float(values.std(ddof=1)) if values.count() > 1 else pd.NA,
            }
        )

    return pd.DataFrame.from_records(records, columns=columns)


def compare_latest_values(data: pd.DataFrame) -> pd.DataFrame:
    """Return each country's latest non-missing value with its observation year."""
    available = data.dropna(subset=["value"])
    columns = ["country_code", "country", "year", "value"]
    if available.empty:
        return pd.DataFrame(columns=columns)
    latest = (
        available.sort_values(["year"], kind="stable")
        .groupby(["country_code", "country"], sort=False, as_index=False)
        .tail(1)
    )
    return latest[columns].sort_values("country", kind="stable").reset_index(drop=True)


def calculate_changes(
    data: pd.DataFrame, *, is_percentage: bool = False
) -> pd.DataFrame:
    """Compare each country's first and last available values.

    For rate indicators, absolute change is a percentage-point change. For
    other indicators, relative change is expressed as a percent when defined.
    """
    columns = [
        "country_code",
        "country",
        "start_year",
        "start_value",
        "end_year",
        "end_value",
        "absolute_change",
        "change_unit",
        "relative_change_pct",
    ]
    available = data.dropna(subset=["value"])
    if available.empty:
        return pd.DataFrame(columns=columns)

    records: list[dict[str, object]] = []
    for (country_code, country), group in available.groupby(
        ["country_code", "country"], sort=False, dropna=False
    ):
        ordered = group.sort_values("year", kind="stable")
        first = ordered.iloc[0]
        last = ordered.iloc[-1]
        start_value, end_value = float(first["value"]), float(last["value"])
        absolute_change = end_value - start_value
        relative_change = (
            pd.NA
            if start_value == 0
            else (absolute_change / abs(start_value)) * 100
        )
        records.append(
            {
                "country_code": country_code,
                "country": country,
                "start_year": int(first["year"]),
                "start_value": start_value,
                "end_year": int(last["year"]),
                "end_value": end_value,
                "absolute_change": absolute_change,
                "change_unit": "percentage points" if is_percentage else "indicator units",
                "relative_change_pct": relative_change,
            }
        )
    return pd.DataFrame.from_records(records, columns=columns)


def find_extrema(data: pd.DataFrame) -> dict[str, pd.Series | None]:
    """Return the minimum and maximum observed rows, excluding missing values."""
    available = data.dropna(subset=["value"])
    if available.empty:
        return {"min": None, "max": None}
    return {
        "min": available.loc[available["value"].idxmin()],
        "max": available.loc[available["value"].idxmax()],
    }

