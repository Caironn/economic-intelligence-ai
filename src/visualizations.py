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

