from __future__ import annotations

import pandas as pd
import pytest

from src.analytics import (
    calculate_rolling_averages,
    calculate_changes,
    calculate_year_over_year_changes,
    compare_latest_values,
    compare_countries_by_year,
    country_correlation_matrices,
    detect_iqr_anomalies,
    find_extrema,
    latest_observation,
    rank_countries_by_year,
    summary_statistics,
)


@pytest.fixture
def sample_data():
    return pd.DataFrame(
        [
            ("SWE", "Sweden", "I", 2020, 1.0),
            ("SWE", "Sweden", "I", 2021, None),
            ("SWE", "Sweden", "I", 2022, 3.0),
            ("DEU", "Germany", "I", 2020, 0.0),
            ("DEU", "Germany", "I", 2022, 2.0),
        ],
        columns=["country_code", "country", "indicator_code", "year", "value"],
    )


def test_summary_statistics_exclude_missing_values(sample_data):
    stats = summary_statistics(sample_data).set_index("country_code")

    assert stats.loc["SWE", "n"] == 2
    assert stats.loc["SWE", "latest_year"] == 2022
    assert stats.loc["SWE", "latest"] == 3.0
    assert stats.loc["SWE", "mean"] == 2.0
    assert stats.loc["SWE", "median"] == 2.0
    assert stats.loc["SWE", "min"] == 1.0
    assert stats.loc["SWE", "max"] == 3.0
    assert stats.loc["SWE", "stddev"] == pytest.approx(2**0.5)


def test_latest_observation_and_country_comparison(sample_data):
    latest = latest_observation(sample_data)
    comparison = compare_latest_values(sample_data).set_index("country_code")

    assert latest["year"] == 2022
    assert comparison.loc["SWE", "year"] == 2022
    assert comparison.loc["SWE", "value"] == 3.0
    assert comparison.loc["DEU", "value"] == 2.0


def test_percentage_indicator_change_is_percentage_points(sample_data):
    changes = calculate_changes(sample_data, is_percentage=True).set_index(
        "country_code"
    )

    assert changes.loc["SWE", "absolute_change"] == 2.0
    assert changes.loc["SWE", "change_unit"] == "percentage points"
    assert pd.isna(changes.loc["DEU", "relative_change_pct"])


def test_regular_indicator_change_and_extrema(sample_data):
    changes = calculate_changes(sample_data).set_index("country_code")
    extrema = find_extrema(sample_data)

    assert changes.loc["SWE", "absolute_change"] == 2.0
    assert changes.loc["SWE", "relative_change_pct"] == 200.0
    assert extrema["min"]["value"] == 0.0
    assert extrema["max"]["value"] == 3.0


def test_all_missing_data_has_no_latest_or_extrema():
    data = pd.DataFrame(
        [("SWE", "Sweden", "I", 2020, None)],
        columns=["country_code", "country", "indicator_code", "year", "value"],
    )

    assert latest_observation(data) is None
    assert compare_latest_values(data).empty
    assert summary_statistics(data).iloc[0]["n"] is pd.NA
    assert find_extrema(data) == {"min": None, "max": None}
    assert calculate_changes(data).empty


def test_rolling_average_requires_complete_consecutive_years():
    data = pd.DataFrame(
        [
            ("SWE", "Sweden", "I", 2019, 1.0),
            ("SWE", "Sweden", "I", 2020, 3.0),
            ("SWE", "Sweden", "I", 2022, 5.0),
            ("SWE", "Sweden", "I", 2023, 7.0),
            ("SWE", "Sweden", "I", 2024, None),
            ("SWE", "Sweden", "I", 2025, 9.0),
        ],
        columns=["country_code", "country", "indicator_code", "year", "value"],
    )

    rolling = calculate_rolling_averages(data, window=2).set_index("year")

    assert rolling.loc[2020, "rolling_average"] == 2.0
    assert pd.isna(rolling.loc[2022, "rolling_average"])
    assert rolling.loc[2023, "rolling_average"] == 6.0
    assert pd.isna(rolling.loc[2024, "rolling_average"])
    assert pd.isna(rolling.loc[2025, "rolling_average"])
    with pytest.raises(ValueError, match="positive integer"):
        calculate_rolling_averages(data, window=0)


def test_year_over_year_changes_require_the_prior_calendar_year():
    data = pd.DataFrame(
        [
            ("SWE", "Sweden", "I", 2020, 3.0),
            ("SWE", "Sweden", "I", 2021, 2.0),
            ("SWE", "Sweden", "I", 2023, 5.0),
            ("SWE", "Sweden", "I", 2024, 4.0),
        ],
        columns=["country_code", "country", "indicator_code", "year", "value"],
    )

    changes = calculate_year_over_year_changes(
        data, is_percentage=True
    ).set_index("year")

    assert changes.loc[2021, "absolute_change"] == -1.0
    assert changes.loc[2021, "change_unit"] == "percentage points"
    assert changes.loc[2021, "relative_change_pct"] == pytest.approx(-100 / 3)
    assert pd.isna(changes.loc[2023, "absolute_change"])
    assert changes.loc[2024, "absolute_change"] == -1.0


def test_country_correlations_use_pairwise_overlapping_years():
    data = pd.DataFrame(
        [
            ("AAA", "Alpha", "I", 2020, 1.0),
            ("AAA", "Alpha", "I", 2021, 2.0),
            ("AAA", "Alpha", "I", 2022, 3.0),
            ("BBB", "Beta", "I", 2020, 2.0),
            ("BBB", "Beta", "I", 2021, 4.0),
            ("BBB", "Beta", "I", 2022, 6.0),
            ("CCC", "Gamma", "I", 2020, 4.0),
            ("CCC", "Gamma", "I", 2023, 8.0),
        ],
        columns=["country_code", "country", "indicator_code", "year", "value"],
    )

    correlations, overlaps = country_correlation_matrices(data, min_periods=3)

    assert correlations.loc["Alpha", "Beta"] == pytest.approx(1.0)
    assert overlaps.loc["Alpha", "Beta"] == 3
    assert overlaps.loc["Alpha", "Gamma"] == 1
    assert pd.isna(correlations.loc["Alpha", "Gamma"])
    with pytest.raises(ValueError, match="at least two"):
        country_correlation_matrices(data, min_periods=1)


def test_historical_ranks_and_same_year_peer_comparison():
    data = pd.DataFrame(
        [
            ("SWE", "Sweden", "I", 2020, 8.0),
            ("DEU", "Germany", "I", 2020, 3.0),
            ("USA", "United States", "I", 2020, 8.0),
            ("SWE", "Sweden", "I", 2021, 5.0),
            ("DEU", "Germany", "I", 2021, 6.0),
        ],
        columns=["country_code", "country", "indicator_code", "year", "value"],
    )

    ranks = rank_countries_by_year(data)
    comparison = compare_countries_by_year(
        data, 2020, is_percentage=True
    ).set_index("country_code")

    tied = ranks.loc[(ranks["year"] == 2020) & (ranks["rank"] == 1)]
    assert set(tied["country_code"]) == {"SWE", "USA"}
    assert comparison.loc["SWE", "peer_median"] == 8.0
    assert comparison.loc["DEU", "rank"] == 3
    assert comparison.loc["DEU", "difference_from_median"] == -5.0
    assert comparison.loc["DEU", "difference_unit"] == "percentage points"
    assert compare_countries_by_year(data, 2019).empty


def test_iqr_anomalies_flag_outliers_and_preserve_unknowns():
    data = pd.DataFrame(
        [
            ("SWE", "Sweden", "I", 2019, 1.0),
            ("SWE", "Sweden", "I", 2020, 2.0),
            ("SWE", "Sweden", "I", 2021, 3.0),
            ("SWE", "Sweden", "I", 2022, 4.0),
            ("SWE", "Sweden", "I", 2023, 100.0),
            ("SWE", "Sweden", "I", 2024, None),
        ],
        columns=["country_code", "country", "indicator_code", "year", "value"],
    )

    anomalies = detect_iqr_anomalies(data).set_index("year")

    assert bool(anomalies.loc[2023, "is_anomaly"])
    assert anomalies.loc[2023, "upper_bound"] == 7.0
    assert not bool(anomalies.loc[2022, "is_anomaly"])
    assert pd.isna(anomalies.loc[2024, "is_anomaly"])
    assert anomalies.loc[2024, "baseline_n"] == 5

    too_short = detect_iqr_anomalies(data.iloc[:4])
    assert too_short["is_anomaly"].isna().all()
    with pytest.raises(ValueError, match="IQR multiplier"):
        detect_iqr_anomalies(data, multiplier=0)

