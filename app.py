"""Streamlit entry point for the Economic Intelligence AI dashboard."""

from __future__ import annotations

from datetime import date

import pandas as pd
import streamlit as st
from streamlit.errors import StreamlitSecretNotFoundError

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
from src.config import (
    COUNTRIES,
    DEFAULT_COUNTRIES,
    DEFAULT_INDICATOR,
    INDICATORS,
)
from src.gemini_analyst import (
    MAX_QUESTION_CHARACTERS,
    GeminiAnalystError,
    get_gemini_api_key,
    run_gemini_analyst,
)
from src.visualizations import (
    anomaly_scatter_chart,
    comparison_chart,
    correlation_heatmap,
    country_comparison_chart,
    historical_ranking_chart,
    historical_chart,
    rolling_average_chart,
    summary_statistic_chart,
    year_over_year_chart,
)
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
    "Statistical comparisons, outlier analysis, and optional AI explanations—"
    "no forecasts or synthetic data."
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
    st.subheader("Statistical options")
    rolling_window = st.slider(
        "Rolling-average window (years)",
        min_value=2,
        max_value=10,
        value=3,
    )
    correlation_min_periods = st.selectbox(
        "Minimum overlapping years for correlation",
        options=[2, 3, 5, 10],
        index=1,
    )
    anomaly_multiplier = st.slider(
        "Anomaly sensitivity (IQR multiplier)",
        min_value=1.0,
        max_value=3.0,
        value=1.5,
        step=0.25,
    )
    ranking_order = st.selectbox(
        "Rank comparison",
        options=["Highest first", "Lowest first"],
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

if not statistics.empty and not statistics["n"].isna().all():
    statistic_labels = {
        "latest": "Latest value",
        "mean": "Mean",
        "median": "Median",
        "min": "Minimum",
        "max": "Maximum",
        "stddev": "Standard deviation",
    }
    selected_statistic = st.selectbox(
        "Interactive statistic to compare",
        options=list(statistic_labels),
        format_func=lambda metric: statistic_labels[metric],
    )
    st.plotly_chart(
        summary_statistic_chart(
            statistics,
            selected_statistic,
            statistic_labels[selected_statistic],
            indicator.unit,
        ),
        width="stretch",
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

rolling_tab, comparison_tab, correlation_tab, anomaly_tab = st.tabs(
    ["Rolling & year-over-year", "Country comparison & rankings", "Correlation", "Anomalies"]
)

with rolling_tab:
    rolling_data = calculate_rolling_averages(data, window=rolling_window)
    st.caption(
        f"Rolling averages require {rolling_window} consecutive calendar years "
        "with an observation in every year; missing years are not bridged."
    )
    st.plotly_chart(
        rolling_average_chart(
            rolling_data, indicator.name, indicator.unit, rolling_window
        ),
        width="stretch",
    )

    year_over_year = calculate_year_over_year_changes(
        data, is_percentage=indicator.is_percentage
    )
    yoy_unit = "percentage points" if indicator.is_percentage else indicator.unit
    st.caption(
        "Year-over-year values compare with the prior calendar year only. "
        f"Absolute changes use {yoy_unit}; missing years remain unavailable."
    )
    available_yoy = year_over_year.dropna(subset=["absolute_change"])
    if available_yoy.empty:
        st.info("No consecutive calendar years have two available observations.")
    else:
        st.plotly_chart(
            year_over_year_chart(year_over_year, indicator.name, yoy_unit),
            width="stretch",
        )
        st.dataframe(
            available_yoy[
                [
                    "country",
                    "year",
                    "value",
                    "previous_year_value",
                    "absolute_change",
                    "change_unit",
                    "relative_change_pct",
                ]
            ].rename(
                columns={
                    "country": "Country",
                    "year": "Year",
                    "value": "Observed value",
                    "previous_year_value": "Prior-year value",
                    "absolute_change": "Absolute change",
                    "change_unit": "Unit",
                    "relative_change_pct": "Relative change (%)",
                }
            ),
            width="stretch",
            hide_index=True,
        )

with comparison_tab:
    descending = ranking_order == "Highest first"
    ranks = rank_countries_by_year(data, ascending=not descending)
    if ranks.empty:
        st.info("No non-missing observations are available for rankings.")
    else:
        st.caption(
            f"Rank 1 is the {'highest' if descending else 'lowest'} observed value. "
            "Each year's ranking includes only countries with an observation that year."
        )
        st.plotly_chart(
            historical_ranking_chart(ranks, indicator.name),
            width="stretch",
        )
        available_years = sorted(int(year) for year in available_data["year"].unique())
        comparison_year = st.select_slider(
            "Same-year country comparison",
            options=available_years,
            value=available_years[-1],
        )
        peer_comparison = compare_countries_by_year(
            data,
            comparison_year,
            is_percentage=indicator.is_percentage,
            ascending=not descending,
        )
        if peer_comparison.empty:
            st.info(f"No country observations are available for {comparison_year}.")
        else:
            st.caption(
                "Peer differences use that calendar year's median; rate-indicator "
                "differences are expressed in percentage points."
            )
            st.plotly_chart(
                country_comparison_chart(
                    peer_comparison, indicator.name, indicator.unit
                ),
                width="stretch",
            )
            st.dataframe(
                peer_comparison.drop(columns=["country_code"]).rename(
                    columns={
                        "country": "Country",
                        "year": "Year",
                        "value": "Value",
                        "rank": "Rank",
                        "peer_median": "Peer median",
                        "difference_from_median": "Difference from median",
                        "difference_unit": "Unit",
                        "relative_difference_pct": "Relative difference (%)",
                    }
                ),
                width="stretch",
                hide_index=True,
            )

with correlation_tab:
    correlations, overlap_counts = country_correlation_matrices(
        data, min_periods=correlation_min_periods
    )
    if correlations.shape[1] < 2:
        st.info("Select at least two countries to compare their historical correlation.")
    else:
        st.caption(
            "Pearson correlations use pairwise complete observations from matching "
            f"calendar years and require at least {correlation_min_periods} overlaps. "
            "Hover a cell to see the matched-year count."
        )
        st.plotly_chart(
            correlation_heatmap(correlations, overlap_counts),
            width="stretch",
        )
        st.dataframe(
            overlap_counts.rename_axis("Country").reset_index(),
            width="stretch",
            hide_index=True,
        )

with anomaly_tab:
    anomalies = detect_iqr_anomalies(
        data,
        multiplier=anomaly_multiplier,
        min_observations=5,
    )
    assessed = anomalies["is_anomaly"].notna().any()
    st.caption(
        f"Exploratory Tukey IQR fences ({anomaly_multiplier:g} × IQR), calculated "
        "separately for each country over this selected period. At least five "
        "non-missing observations are needed; flags are not forecasts or causal claims."
    )
    if not assessed:
        st.info("There are not enough observations per country to assess outliers.")
    else:
        st.plotly_chart(
            anomaly_scatter_chart(anomalies, indicator.name),
            width="stretch",
        )
        flagged = anomalies.loc[anomalies["is_anomaly"].fillna(False)]
        if flagged.empty:
            st.info("No observations fall outside the selected IQR fences.")
        else:
            st.dataframe(
                flagged[
                    [
                        "country",
                        "year",
                        "value",
                        "lower_bound",
                        "upper_bound",
                        "baseline_n",
                    ]
                ].rename(
                    columns={
                        "country": "Country",
                        "year": "Year",
                        "value": "Observed value",
                        "lower_bound": "Lower IQR fence",
                        "upper_bound": "Upper IQR fence",
                        "baseline_n": "Baseline observations",
                    }
                ),
                width="stretch",
                hide_index=True,
            )

st.subheader("AI Analyst (optional)")
st.caption(
    "Ask a question about economic indicators. The analyst can only use its "
    "fixed World Bank data and statistical tools; it cannot execute code."
)
st.caption(
    "Questions and tool results are sent to Google Gemini to generate an answer. "
    "Do not include personal or sensitive information. AI explanations can be wrong."
)
try:
    gemini_api_key = get_gemini_api_key(st.secrets)
except StreamlitSecretNotFoundError:
    gemini_api_key = None

if not gemini_api_key:
    st.info(
        "The AI Analyst is disabled because `GEMINI_API_KEY` is not configured. "
        "The World Bank dashboard remains fully available. Add the key to "
        "`.streamlit/secrets.toml` locally or the app's Streamlit Community Cloud "
        "Secrets settings to enable it."
    )
else:
    with st.form("gemini_analyst_form"):
        analyst_question = st.text_area(
            "Question",
            placeholder="How did GDP growth change for these countries?",
            max_chars=MAX_QUESTION_CHARACTERS,
        )
        analyst_submitted = st.form_submit_button("Ask the AI Analyst")

    if analyst_submitted:
        try:
            with st.spinner("Fetching World Bank data and preparing the analysis..."):
                analyst_response = run_gemini_analyst(
                    analyst_question,
                    gemini_api_key,
                    dashboard_context={
                        "country_codes": selected_countries,
                        "indicator_code": indicator_code,
                        "start_year": start_year,
                        "end_year": end_year,
                    },
                )
        except GeminiAnalystError as exc:
            st.error(f"The AI Analyst could not answer: {exc}")
        else:
            st.markdown("#### Model-generated interpretation")
            st.markdown(analyst_response.answer)
            st.caption(
                f"Generated by `{analyst_response.model}`. This is an AI "
                "interpretation, not an official World Bank statement."
            )
            st.markdown("#### Executed tools and source data")
            for index, execution in enumerate(
                analyst_response.tool_executions, start=1
            ):
                with st.expander(
                    f"{index}. `{execution.name}`", expanded=True
                ):
                    st.markdown("Tool arguments")
                    st.json(execution.arguments)
                    st.markdown("World Bank observations and calculations returned")
                    st.json(execution.result)
                    source = execution.result.get("source", {})
                    if source.get("url"):
                        st.markdown(
                            f"Source: [{source.get('label', 'World Bank')}]"
                            f"({source['url']})"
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

