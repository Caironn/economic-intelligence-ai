# Economic Intelligence AI

A lightweight dashboard for exploring historical economic indicators from the
World Bank. It combines official observations with transparent descriptive and
statistical analysis—no forecasting or generated economic values.

**Live app:** [economic-intelligence-ai.streamlit.app](https://economic-intelligence-ai.streamlit.app/)<br>
**Repository:** [Caironn/economic-intelligence-ai](https://github.com/Caironn/economic-intelligence-ai)<br>
**Screenshot:** [Add dashboard screenshot](#)

## Features

- Select Sweden, Norway, Denmark, Finland, Germany, the United Kingdom, and the
  United States; Sweden, Germany, and the United States are selected by default.
- Explore GDP growth, consumer-price inflation, unemployment, or GDP per capita.
- Choose an inclusive calendar-year range (the default is the latest 20 years).
- Review the latest available observation and year, historical mean, minimum,
  and maximum for a focus country.
- Compare countries using their latest non-missing values and observation years.
- Inspect summary statistics and first-to-last observed changes. Changes in
  percentage indicators are reported in percentage points.
- Compare interactive summaries by latest value, mean, median, extrema, or
  standard deviation.
- Explore trailing rolling averages and calendar-year-over-year changes. A
  rolling window requires a complete run of consecutive, non-missing years;
  year-over-year values only compare adjacent calendar years.
- Review same-year country comparisons against the peer median and historical
  within-year rankings.
- Explore Pearson correlations using only pairwise overlapping years, with
  matched-year counts shown for each country pair.
- Flag statistical outliers with a per-country Tukey IQR rule. These are
  descriptive historical flags, not predictions or causal explanations.
- Expand the raw, normalized observations and download them as CSV.
- Retain missing values as gaps; the app never fills missing observations with
  zero or fabricates data.

## Data source and attribution

Data are retrieved at runtime from the [World Bank Indicators API v2](https://api.worldbank.org/v2/).
The dashboard uses these World Development Indicators:

| Indicator | World Bank code |
| --- | --- |
| GDP growth (annual %) | `NY.GDP.MKTP.KD.ZG` |
| Inflation, consumer prices (annual %) | `FP.CPI.TOTL.ZG` |
| Unemployment, total (% of total labor force) | `SL.UEM.TOTL.ZS` |
| GDP per capita (current US$) | `NY.GDP.PCAP.CD` |

Please attribute source data to the World Bank and link to the relevant
indicator page when reusing it. The World Bank may revise historical values;
coverage, definitions, and reporting dates can differ between countries and
indicators. This project is an exploratory tool, not financial or policy advice.

## Technology

- Python 3.11+
- Streamlit for the dashboard
- Pandas for typed, missing-aware data handling and descriptive analytics
- Plotly for interactive charts
- Requests for the paginated World Bank API client
- Pytest for tests (network calls are mocked)

## Install and run

```bash
python -m venv .venv
```

Activate the virtual environment, then install and launch:

```bash
python -m pip install -r requirements.txt
streamlit run app.py
```

No API key or other credentials are required. The dashboard fetches current
observations from the World Bank API and caches successful results for six
hours per Streamlit process.

## Tests

```bash
python -m pip install -r requirements-dev.txt
python -m pytest
```

The test suite uses mocked HTTP responses and does not depend on network access.

## Deploy to Streamlit Community Cloud

1. Push this project to a GitHub repository.
2. In [Streamlit Community Cloud](https://share.streamlit.io/), create an app
   from that repository and select `app.py` as the entry point.
3. Use Python 3.11 or newer and `requirements.txt` for dependency installation.
4. Deploy. No secrets or credentials are needed.

## Project status

Phases 1 and 2 are implemented. The later roadmap phases are planned only and
are not part of this release.
