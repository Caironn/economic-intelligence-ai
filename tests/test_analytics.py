from __future__ import annotations

import pandas as pd
import pytest

from src.analytics import (
    calculate_changes,
    compare_latest_values,
    find_extrema,
    latest_observation,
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

