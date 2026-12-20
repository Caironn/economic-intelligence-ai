"""Pure data analysis helpers used by the dashboard and unit tests."""

from __future__ import annotations

import math

import pandas as pd


def _country_columns(data: pd.DataFrame) -> list[str]:
    columns = [column for column in ("country_code", "country") if column in data]
    if not columns:
        raise ValueError("Data must include a country code or country column.")
    if "indicator_code" in data:
        columns.append("indicator_code")
    return columns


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


def calculate_rolling_averages(
    data: pd.DataFrame, *, window: int = 3
) -> pd.DataFrame:
    """Calculate trailing averages only across consecutive, complete years."""
    if isinstance(window, bool) or not isinstance(window, int) or window < 1:
        raise ValueError("The rolling-average window must be a positive integer.")

    country_columns = _country_columns(data)
    result = data.sort_values(
        country_columns + ["year"], kind="stable"
    ).reset_index(drop=True).copy()
    result["rolling_average"] = float("nan")

    for _, group in result.groupby(
        country_columns, sort=False, dropna=False
    ):
        years = group["year"].tolist()
        values = group["value"].tolist()
        averages: list[float] = []
        for end in range(len(group)):
            start = end - window + 1
            if start < 0:
                averages.append(float("nan"))
                continue
            window_years = years[start : end + 1]
            window_values = values[start : end + 1]
            consecutive = all(
                window_years[index] == window_years[index - 1] + 1
                for index in range(1, len(window_years))
            )
            if not consecutive or any(pd.isna(value) for value in window_values):
                averages.append(float("nan"))
            else:
                averages.append(
                    sum(float(value) for value in window_values) / window
                )
        result.loc[group.index, "rolling_average"] = averages

    return result


def calculate_year_over_year_changes(
    data: pd.DataFrame, *, is_percentage: bool = False
) -> pd.DataFrame:
    """Compare each observation with the same country's prior calendar year.

    Missing years or values remain unavailable; the function never compares
    against a country's merely previous available observation.
    """
    country_columns = _country_columns(data)
    columns = country_columns + [
        "year",
        "value",
        "previous_year_value",
        "absolute_change",
        "change_unit",
        "relative_change_pct",
    ]
    if data.empty:
        return pd.DataFrame(columns=columns)

    keys = country_columns + ["year"]
    previous = data[keys + ["value"]].copy()
    previous["year"] = previous["year"] + 1
    previous = previous.rename(columns={"value": "previous_year_value"})
    result = data[keys + ["value"]].merge(
        previous,
        on=keys,
        how="left",
        sort=False,
        validate="one_to_one",
    )
    valid = result["value"].notna() & result["previous_year_value"].notna()
    result["absolute_change"] = (
        result["value"] - result["previous_year_value"]
    ).where(valid)
    result["relative_change_pct"] = (
        result["absolute_change"]
        .div(result["previous_year_value"].abs())
        .mul(100)
        .where(valid & result["previous_year_value"].ne(0))
    )
    result["change_unit"] = (
        "percentage points" if is_percentage else "indicator units"
    )
    return result[columns].sort_values(
        country_columns + ["year"], kind="stable"
    ).reset_index(drop=True)


def country_correlation_matrices(
    data: pd.DataFrame, *, min_periods: int = 3
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return country correlations and pairwise overlap counts by calendar year."""
    if isinstance(min_periods, bool) or not isinstance(min_periods, int) or min_periods < 2:
        raise ValueError("Correlation requires at least two overlapping years.")
    if data.empty:
        return pd.DataFrame(), pd.DataFrame()
    if not {"country_code", "country", "year", "value"}.issubset(data.columns):
        raise ValueError("Correlation data must include country, year, and value columns.")

    labels = (
        data[["country_code", "country"]]
        .drop_duplicates("country_code")
        .set_index("country_code")["country"]
        .to_dict()
    )
    wide = data.pivot(index="year", columns="country_code", values="value").sort_index()
    correlations = wide.corr(method="pearson", min_periods=min_periods)
    present = wide.notna().astype("int64")
    overlap_counts = present.T.dot(present)
    return (
        correlations.rename(index=labels, columns=labels),
        overlap_counts.rename(index=labels, columns=labels),
    )


def rank_countries_by_year(
    data: pd.DataFrame, *, ascending: bool = False
) -> pd.DataFrame:
    """Rank observed country values within each year; ties share a rank."""
    columns = ["country_code", "country", "year", "value", "rank"]
    available = data.dropna(subset=["value"])
    if available.empty:
        return pd.DataFrame(columns=columns)
    ranked = available.copy()
    ranked["rank"] = ranked.groupby("year", sort=False)["value"].rank(
        method="min", ascending=ascending
    ).astype("int64")
    return ranked[columns].sort_values(
        ["year", "rank", "country"], kind="stable"
    ).reset_index(drop=True)


def compare_countries_by_year(
    data: pd.DataFrame,
    year: int,
    *,
    is_percentage: bool = False,
    ascending: bool = False,
) -> pd.DataFrame:
    """Compare countries on the same calendar year and against that year's median."""
    columns = [
        "country_code",
        "country",
        "year",
        "value",
        "rank",
        "peer_median",
        "difference_from_median",
        "difference_unit",
        "relative_difference_pct",
    ]
    available = data.loc[(data["year"] == year) & data["value"].notna()].copy()
    if available.empty:
        return pd.DataFrame(columns=columns)

    peer_median = float(available["value"].median())
    available["rank"] = available["value"].rank(
        method="min", ascending=ascending
    ).astype("int64")
    available["peer_median"] = peer_median
    available["difference_from_median"] = available["value"] - peer_median
    available["difference_unit"] = (
        "percentage points" if is_percentage else "indicator units"
    )
    if peer_median == 0:
        available["relative_difference_pct"] = float("nan")
    else:
        available["relative_difference_pct"] = (
            available["difference_from_median"] / abs(peer_median) * 100
        )
    return available[columns].sort_values(
        ["rank", "country"], kind="stable"
    ).reset_index(drop=True)


def detect_iqr_anomalies(
    data: pd.DataFrame,
    *,
    multiplier: float = 1.5,
    min_observations: int = 5,
) -> pd.DataFrame:
    """Flag historical outliers using per-country Tukey IQR fences.

    Values are assessed against the selected period's own distribution. Rows
    with missing values or too few observations receive an unknown flag.
    """
    if not math.isfinite(multiplier) or multiplier <= 0:
        raise ValueError("The IQR multiplier must be a finite positive number.")
    if (
        isinstance(min_observations, bool)
        or not isinstance(min_observations, int)
        or min_observations < 1
    ):
        raise ValueError("Minimum observations must be a positive integer.")

    country_columns = _country_columns(data)
    result = data.reset_index(drop=True).copy()
    result["lower_bound"] = float("nan")
    result["upper_bound"] = float("nan")
    result["baseline_n"] = pd.Series(pd.NA, index=result.index, dtype="Int64")
    result["is_anomaly"] = pd.Series(pd.NA, index=result.index, dtype="boolean")

    for _, group in result.groupby(
        country_columns, sort=False, dropna=False
    ):
        values = group["value"].dropna().astype(float)
        if len(values) < min_observations:
            continue
        first_quartile, third_quartile = values.quantile([0.25, 0.75])
        spread = third_quartile - first_quartile
        lower_bound = float(first_quartile - multiplier * spread)
        upper_bound = float(third_quartile + multiplier * spread)
        result.loc[group.index, "lower_bound"] = lower_bound
        result.loc[group.index, "upper_bound"] = upper_bound
        result.loc[group.index, "baseline_n"] = len(values)
        observed_index = group.index[group["value"].notna()]
        observed_values = result.loc[observed_index, "value"].astype(float)
        result.loc[observed_index, "is_anomaly"] = (
            observed_values.lt(lower_bound) | observed_values.gt(upper_bound)
        )
    return result

