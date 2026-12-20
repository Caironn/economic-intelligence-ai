# Economic Intelligence AI

A lightweight dashboard for exploring historical economic indicators from the
World Bank. It combines official observations with transparent descriptive and
statistical analysis—no forecasting or generated economic values.

**Live app:** [economic-intelligence-ai.streamlit.app](https://economic-intelligence-ai.streamlit.app/)<br>
**Repository:** [Caironn/economic-intelligence-ai](https://github.com/Caironn/economic-intelligence-ai)<br>
**Dashboard screenshot:**

![Economic Intelligence AI dashboard with live World Bank data and the optional AI Analyst near the top](assets/dashboard.png)

## Features

- Get a beginner-friendly reading guide and plain-language help beside each
  setting and analysis section.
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
- Ask the optional Gemini AI Analyst natural-language questions grounded in
  five fixed World Bank-backed tools: retrieve observations, compare countries,
  calculate summary statistics and changes, analyze rolling/year-over-year
  trends, or calculate pairwise correlations.
- Find the optional AI Analyst near the top of the dashboard, with clear setup
  instructions when no Gemini key is configured.
- Inspect each AI tool call, its validated arguments, returned observations or
  calculations, and the World Bank API source link. AI interpretation is
  labeled separately from source data; arbitrary code execution is not exposed.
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

No API key is required for the World Bank dashboard. The optional Gemini AI
Analyst is disabled without `GEMINI_API_KEY`; the dashboard remains fully
available. World Bank responses are cached for six hours per Streamlit process.

## Gemini AI Analyst

The analyst uses the stable `gemini-3.5-flash-lite` model through Google's
official `google-genai` SDK and GenerateContent API. Its fixed allowlist contains
five read-only functions for World Bank observations and the project's existing
statistical calculations. Function arguments are validated against supported
countries, indicators, and bounded year ranges. A response is accepted only
after at least one tool executes; tool calls, results, and source URLs are
visible in the dashboard. The implementation does not execute model-generated
code.

Each question is limited to 1,500 characters, at most five tool calls, 20
calendar years per request, and 32,000 serialized tool-result characters. The
SDK request has a 30-second timeout, one attempt, at most six model rounds, and
512 output tokens per round. Conversation history is kept for the single
question and is not saved by this app. Tool data and the user's question are
sent to Google for generation; do not send sensitive information. Google's
data-use terms and quotas depend on account and service settings, so review
the current API terms and pricing before use.

Configure `GEMINI_API_KEY` without committing it:

- **Local:** create `.streamlit/secrets.toml` with
  `GEMINI_API_KEY = "your-key"`. This file is ignored by Git.
- **Community Cloud:** open the app's settings, choose **Secrets**, and add the
  same TOML entry. The deployed dashboard can also run without the secret.

Gemini references: [Flash-Lite model and capabilities](https://ai.google.dev/gemini-api/docs/models/gemini-3.5-flash-lite),
[GenerateContent API](https://ai.google.dev/api/generate-content),
[Google Gen AI SDK for Python](https://googleapis.github.io/python-genai/),
[function calling](https://ai.google.dev/gemini-api/docs/function-calling),
[pricing and data use](https://ai.google.dev/gemini-api/docs/pricing), and
[API key guidance](https://ai.google.dev/gemini-api/docs/api-key).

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
4. Deploy. The core dashboard needs no secrets; the optional AI Analyst needs
   `GEMINI_API_KEY` configured in the app's **Secrets** settings.

## Project status

Phases 1, 2, and 3 are implemented. Later phases remain planned only.
