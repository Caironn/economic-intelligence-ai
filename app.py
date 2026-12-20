"""Streamlit entry point for the Economic Intelligence AI dashboard."""

from __future__ import annotations

from datetime import date

import pandas as pd
import streamlit as st

from src.analytics import (
    calculate_changes,
    compare_latest_values,
    find_extrema,
    latest_observation,
    summary_statistics,
)
from src.config import (
    COUNTRIES,
    DEFAULT_COUNTRIES,
    DEFAULT_INDICATOR,
    INDICATORS,
)
from src.visualizations import comparison_chart, historical_chart
from src.world_bank import WorldBankAPIError, fetch_indicator_data

st.set_page_config(
    page_title="Economic Intelligence AI",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_data(show_spinner=False, ttl=6 * 60 * 60)
def load_indicator_data(
    country_codes: tuple[str, ...],
    indicator_code: str,
    start_year: int,
    end_year: int,
) -> pd.DataFrame:
    """Cache successful World Bank responses for six hours."""
    return fetch_indicator_data(
        list(country_codes), indicator_code, start_year, end_year
    )


def _format_value(value: object, unit: str) -> str:
    if pd.isna(value):
        return "—"
    if unit == "current US$":
        return f"${float(value):,.2f}"
    return f"{float(value):,.2f}{unit}"


st.title("Economic Intelligence AI")
st.caption(
    "Explore official World Bank indicators across selected countries. "
    "Phase 1 provides transparent historical analysis—no forecasts or synthetic data."
)

with st.sidebar:
    st.header("Explore the data")
    selected_countries = st.multiselect(
        "Countries",
        options=list(COUNTRIES),
        default=DEFAULT_COUNTRIES,
        format_func=lambda code: COUNTRIES[code],
        help="Choose one or more countries.",
    )
    indicator_code = st.selectbox(
        "Indicator",
        options=list(INDICATORS),
        index=list(INDICATORS).index(DEFAULT_INDICATOR),
        format_func=lambda code: INDICATORS[code].name,
    )
    current_year = date.today().year
    start_year, end_year = st.slider(
        "Calendar years",
        min_value=1960,
        max_value=current_year,
        value=(current_year - 19, current_year),
        help="The range is inclusive. Years with missing observations remain missing.",
    )
    st.caption("Source: World Bank Indicators API v2")

indicator = INDICATORS[indicator_code]
if not selected_countries:
    st.info("Select at least one country to explore its data.")
    st.stop()
if start_year > end_year:
    st.error("The start year must not be after the end year.")
    st.stop()

try:
    with st.spinner("Loading official World Bank observations..."):
        data = load_indicator_data(
            tuple(selected_countries), indicator_code, start_year, end_year
        )
except WorldBankAPIError as exc:
    st.error(f"Could not load data: {exc}")
    st.caption("Check your connection and try again. No values have been imputed.")
    st.stop()

if data.empty:
    st.warning(
        "The World Bank API returned no observations for this selection and year range."
    )
    st.stop()

available_data = data.dropna(subset=["value"])
if available_data.empty:
    st.warning(
        "No non-missing observations are available for this selection and year range."
    )

st.subheader("At a glance")
if not available_data.empty:
    headline_country = st.selectbox(
        "Headline country",
        options=selected_countries,
        format_func=lambda code: COUNTRIES[code],
    )
    headline_data = data.loc[data["country_code"] == headline_country]
    latest = latest_observation(headline_data)
    headline_values = headline_data["value"].dropna()
    metric_cols = st.columns(4)
    if latest is not None:
        metric_cols[0].metric(
            f"Latest · {COUNTRIES[headline_country]}",
            _format_value(latest["value"], indicator.unit),
            f"Year {int(latest['year'])}",
        )
    metric_cols[1].metric(
        "Historical mean",
        _format_value(headline_values.mean(), indicator.unit),
        f"{len(headline_values)} observations",
    )
    extrema = find_extrema(headline_data)
    minimum, maximum = extrema["min"], extrema["max"]
    metric_cols[2].metric(
        "Historical minimum",
        _format_value(minimum["value"], indicator.unit) if minimum is not None else "—",
        f"Year {int(minimum['year'])}" if minimum is not None else "",
    )
    metric_cols[3].metric(
        "Historical maximum",
        _format_value(maximum["value"], indicator.unit) if maximum is not None else "—",
        f"Year {int(maximum['year'])}" if maximum is not None else "",
    )
    st.caption(
        f"Headline statistics use {COUNTRIES[headline_country]} observations "
        f"from {start_year}–{end_year}; missing values are excluded."
    )

st.subheader("Historical trend")
st.caption("Gaps indicate years for which the source has no observation.")
st.plotly_chart(
    historical_chart(data, indicator.name, indicator.unit),
    width="stretch",
)

latest_values = compare_latest_values(data)
st.subheader("Latest country comparison")
if latest_values.empty:
    st.info("There are no non-missing values to compare.")
else:
    st.plotly_chart(
        comparison_chart(latest_values, indicator.name, indicator.unit),
        width="stretch",
    )

st.subheader("Summary statistics")
statistics = summary_statistics(data)
if statistics.empty or statistics["n"].isna().all():
    st.info("No non-missing observations are available for summary statistics.")
else:
    display_statistics = statistics.rename(
        columns={
            "country": "Country",
            "n": "Observations (n)",
            "latest_year": "Latest year",
            "latest": "Latest",
            "mean": "Mean",
            "median": "Median",
            "min": "Minimum",
            "max": "Maximum",
            "stddev": "Std. dev.",
        }
    ).drop(columns=["country_code"])
    st.dataframe(
        display_statistics.style.format(
            {
                "Latest": lambda value: _format_value(value, indicator.unit),
                "Mean": lambda value: _format_value(value, indicator.unit),
                "Median": lambda value: _format_value(value, indicator.unit),
                "Minimum": lambda value: _format_value(value, indicator.unit),
                "Maximum": lambda value: _format_value(value, indicator.unit),
                "Std. dev.": lambda value: _format_value(value, indicator.unit),
            },
            na_rep="—",
        ),
        width="stretch",
        hide_index=True,
    )

changes = calculate_changes(data, is_percentage=indicator.is_percentage)
if not changes.empty:
    unit_label = "percentage points" if indicator.is_percentage else indicator.unit
    st.caption(
        "First-to-last observed change across the selected range: "
        f"absolute change is shown in {unit_label}; relative change is undefined "
        "when the first value is zero."
    )
    st.dataframe(
        changes[
            [
                "country",
                "start_year",
                "end_year",
                "absolute_change",
                "change_unit",
                "relative_change_pct",
            ]
        ].rename(
            columns={
                "country": "Country",
                "start_year": "First year",
                "end_year": "Last year",
                "absolute_change": "Absolute change",
                "change_unit": "Unit",
                "relative_change_pct": "Relative change (%)",
            }
        ),
        width="stretch",
        hide_index=True,
    )

with st.expander("Raw World Bank observations"):
    st.dataframe(data, width="stretch", hide_index=True)
    csv = data.to_csv(index=False).encode("utf-8")
    st.download_button(
        "Download CSV",
        data=csv,
        file_name=f"world-bank-{indicator_code.replace('.', '-')}-{start_year}-{end_year}.csv",
        mime="text/csv",
    )

st.divider()
st.caption(
    "Data source: World Bank, World Development Indicators. Values are subject to "
    "revision by the source; availability and reporting periods vary by indicator."
)

