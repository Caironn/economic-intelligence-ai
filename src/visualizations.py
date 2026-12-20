"""Plotly charts for historical trends and latest country comparisons."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go


def historical_chart(
    data: pd.DataFrame, indicator_name: str, unit: str
) -> go.Figure:
    """Build a line chart that leaves null observations as visible gaps."""
    frame = data.sort_values(["country", "year"], kind="stable")
    figure = px.line(
        frame,
        x="year",
        y="value",
        color="country",
        markers=True,
        custom_data=["country_code"],
        labels={"year": "Year", "value": f"Value ({unit})", "country": "Country"},
        title=f"{indicator_name} over time",
    )
    figure.update_traces(
        connectgaps=False,
        hovertemplate="%{fullData.name}<br>Year: %{x}<br>Value: %{y:,.3f}<extra></extra>",
    )
    figure.update_layout(legend_title_text="Country", hovermode="x unified")
    return figure


def comparison_chart(data: pd.DataFrame, indicator_name: str, unit: str) -> go.Figure:
    """Compare latest available values and expose their years in hover details."""
    frame = data.copy()
    frame["country_label"] = frame.apply(
        lambda row: f"{row['country']} ({int(row['year'])})", axis=1
    )
    figure = px.bar(
        frame,
        x="country_label",
        y="value",
        color="country",
        custom_data=["year"],
        labels={"country_label": "Country (latest year)", "value": f"Value ({unit})"},
        title=f"Latest available {indicator_name}",
    )
    figure.update_traces(
        hovertemplate="%{x}<br>Value: %{y:,.3f}<extra></extra>"
    )
    figure.update_layout(showlegend=False)
    return figure


def rolling_average_chart(
    data: pd.DataFrame, indicator_name: str, unit: str, window: int
) -> go.Figure:
    """Overlay source values and complete-window trailing averages."""
    frame = data.sort_values(["country", "year"], kind="stable")
    figure = go.Figure()
    colors = px.colors.qualitative.Plotly
    for index, (country, group) in enumerate(
        frame.groupby("country", sort=False, dropna=False)
    ):
        color = colors[index % len(colors)]
        figure.add_trace(
            go.Scatter(
                x=group["year"],
                y=group["value"],
                mode="lines+markers",
                name=str(country),
                legendgroup=str(country),
                line={"color": color},
                connectgaps=False,
                hovertemplate=f"{country}<br>Year: %{{x}}<br>Value: %{{y:,.3f}}<extra></extra>",
            )
        )
        figure.add_trace(
            go.Scatter(
                x=group["year"],
                y=group["rolling_average"],
                mode="lines",
                name=f"{country} · {window}-year average",
                legendgroup=str(country),
                line={"color": color, "dash": "dash", "width": 3},
                connectgaps=False,
                hovertemplate=(
                    f"{country} · {window}-year average"
                    "<br>Year: %{x}<br>Value: %{y:,.3f}<extra></extra>"
                ),
            )
        )
    figure.update_layout(
        title=f"{indicator_name}: observations and {window}-year averages",
        xaxis_title="Year",
        yaxis_title=f"Value ({unit})",
        hovermode="x unified",
    )
    return figure


def year_over_year_chart(
    data: pd.DataFrame, indicator_name: str, change_unit: str
) -> go.Figure:
    """Show calendar-year changes without bridging missing years."""
    frame = data.sort_values(["country", "year"], kind="stable")
    figure = px.line(
        frame,
        x="year",
        y="absolute_change",
        color="country",
        markers=True,
        labels={
            "year": "Year",
            "absolute_change": f"Year-over-year change ({change_unit})",
            "country": "Country",
        },
        title=f"Year-over-year change in {indicator_name}",
    )
    figure.update_traces(connectgaps=False)
    figure.add_hline(y=0, line_color="gray", line_dash="dot")
    figure.update_layout(hovermode="x unified")
    return figure


def correlation_heatmap(
    correlations: pd.DataFrame, overlap_counts: pd.DataFrame
) -> go.Figure:
    """Display pairwise country correlations and matched-year counts."""
    figure = go.Figure(
        data=go.Heatmap(
            z=correlations.to_numpy(),
            x=correlations.columns.tolist(),
            y=correlations.index.tolist(),
            customdata=overlap_counts.to_numpy(),
            colorscale="RdBu",
            zmin=-1,
            zmax=1,
            zmid=0,
            colorbar={"title": "Pearson r"},
            hovertemplate=(
                "%{y} × %{x}<br>Correlation: %{z:.3f}"
                "<br>Overlapping years: %{customdata}<extra></extra>"
            ),
        )
    )
    figure.update_layout(
        title="Country correlations across overlapping years",
        xaxis_title="Country",
        yaxis_title="Country",
    )
    return figure


def historical_ranking_chart(data: pd.DataFrame, indicator_name: str) -> go.Figure:
    """Show how each country's within-year rank changes over time."""
    frame = data.sort_values(["country", "year"], kind="stable")
    figure = px.line(
        frame,
        x="year",
        y="rank",
        color="country",
        markers=True,
        custom_data=["value"],
        labels={"year": "Year", "rank": "Rank", "country": "Country"},
        title=f"Historical country rankings · {indicator_name}",
    )
    figure.update_traces(
        hovertemplate=(
            "%{fullData.name}<br>Year: %{x}<br>Rank: %{y}"
            "<br>Value: %{customdata[0]:,.3f}<extra></extra>"
        ),
        connectgaps=False,
    )
    figure.update_yaxes(autorange="reversed", dtick=1)
    return figure


def country_comparison_chart(
    data: pd.DataFrame, indicator_name: str, unit: str
) -> go.Figure:
    """Compare same-year values against a shared peer median."""
    figure = px.bar(
        data,
        x="country",
        y="value",
        color="country",
        custom_data=["rank", "difference_from_median", "difference_unit"],
        labels={"country": "Country", "value": f"Value ({unit})"},
        title=f"{indicator_name} by country · {int(data['year'].iloc[0])}",
    )
    figure.update_traces(
        hovertemplate=(
            "%{x}<br>Value: %{y:,.3f}<br>Rank: %{customdata[0]}"
            "<br>Difference from peer median: %{customdata[1]:,.3f} "
            "%{customdata[2]}<extra></extra>"
        )
    )
    figure.add_hline(
        y=float(data["peer_median"].iloc[0]),
        line_color="gray",
        line_dash="dash",
        annotation_text="Peer median",
    )
    figure.update_layout(showlegend=False)
    return figure


def summary_statistic_chart(
    statistics: pd.DataFrame,
    metric: str,
    metric_label: str,
    unit: str,
) -> go.Figure:
    """Plot a selectable descriptive statistic with context in hover details."""
    frame = statistics.dropna(subset=[metric]).copy()
    figure = px.bar(
        frame,
        x="country",
        y=metric,
        custom_data=["n", "latest_year"],
        labels={"country": "Country", metric: f"{metric_label} ({unit})"},
        title=f"{metric_label} by country",
    )
    figure.update_traces(
        hovertemplate=(
            "%{x}<br>"
            f"{metric_label}: %{{y:,.3f}} {unit}"
            "<br>Valid observations: %{customdata[0]}"
            "<br>Latest observation year: %{customdata[1]}<extra></extra>"
        )
    )
    figure.update_layout(showlegend=False)
    return figure


def anomaly_scatter_chart(data: pd.DataFrame, indicator_name: str) -> go.Figure:
    """Plot observed values and distinguish IQR-flagged outliers."""
    frame = data.loc[data["is_anomaly"].notna() & data["value"].notna()].copy()
    frame["status"] = frame["is_anomaly"].map(
        {True: "Flagged outlier", False: "Within IQR fences"}
    )
    figure = px.scatter(
        frame,
        x="year",
        y="value",
        color="country",
        symbol="status",
        symbol_map={"Flagged outlier": "x", "Within IQR fences": "circle"},
        custom_data=["lower_bound", "upper_bound"],
        labels={"year": "Year", "value": "Observed value", "country": "Country"},
        title=f"Historical IQR outliers · {indicator_name}",
    )
    figure.update_traces(
        hovertemplate=(
            "%{fullData.name}<br>Year: %{x}<br>Value: %{y:,.3f}"
            "<br>Lower fence: %{customdata[0]:,.3f}"
            "<br>Upper fence: %{customdata[1]:,.3f}<extra></extra>"
        )
    )
    return figure

