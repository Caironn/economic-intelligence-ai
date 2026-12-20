"""Small, validated client for the World Bank Indicators API v2."""

from __future__ import annotations

from typing import Any

import pandas as pd
import requests

from src.config import (
    COUNTRIES,
    PAGE_SIZE,
    REQUEST_TIMEOUT_SECONDS,
    WORLD_BANK_API_BASE,
)

DATA_COLUMNS = [
    "country_code",
    "country",
    "indicator_code",
    "year",
    "value",
]


class WorldBankAPIError(Exception):
    """Raised when the World Bank API cannot return usable indicator data."""


def _empty_frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "country_code": pd.Series(dtype="string"),
            "country": pd.Series(dtype="string"),
            "indicator_code": pd.Series(dtype="string"),
            "year": pd.Series(dtype="int64"),
            "value": pd.Series(dtype="float64"),
        },
        columns=DATA_COLUMNS,
    )


def _parse_payload(payload: Any) -> tuple[list[dict[str, Any]], int]:
    if not isinstance(payload, list) or len(payload) < 2:
        raise WorldBankAPIError("The World Bank API returned an invalid response.")

    metadata, observations = payload[0], payload[1]
    if not isinstance(metadata, dict) or not isinstance(observations, list):
        raise WorldBankAPIError("The World Bank API response has an invalid structure.")

    try:
        pages = int(metadata["pages"])
    except (KeyError, TypeError, ValueError) as exc:
        raise WorldBankAPIError("The World Bank API response is missing pagination metadata.") from exc

    if pages < 0:
        raise WorldBankAPIError("The World Bank API returned invalid pagination metadata.")
    if any(not isinstance(item, dict) for item in observations):
        raise WorldBankAPIError("The World Bank API returned a malformed observation.")
    return observations, pages


def _observation_to_row(
    observation: dict[str, Any], requested_indicator: str
) -> dict[str, Any]:
    country = observation.get("country")
    if not isinstance(country, dict) or not isinstance(country.get("value"), str):
        raise WorldBankAPIError("An API observation is missing its country metadata.")

    country_code = observation.get("countryiso3code")
    indicator = observation.get("indicator")
    year = observation.get("date")
    if (
        not isinstance(country_code, str)
        or not country_code
        or not isinstance(indicator, dict)
        or indicator.get("id") != requested_indicator
    ):
        raise WorldBankAPIError("An API observation is missing or mismatching its codes.")
    try:
        parsed_year = int(year)
    except (TypeError, ValueError) as exc:
        raise WorldBankAPIError("An API observation has an invalid year.") from exc

    raw_value = observation.get("value")
    if raw_value is None:
        value = float("nan")
    else:
        try:
            value = float(raw_value)
        except (TypeError, ValueError) as exc:
            raise WorldBankAPIError("An API observation has an invalid numeric value.") from exc

    return {
        "country_code": country_code,
        "country": country["value"],
        "indicator_code": requested_indicator,
        "year": parsed_year,
        "value": value,
    }


def fetch_indicator_data(
    country_codes: list[str],
    indicator_code: str,
    start_year: int,
    end_year: int,
    *,
    timeout: int = REQUEST_TIMEOUT_SECONDS,
    session: requests.Session | None = None,
) -> pd.DataFrame:
    """Fetch one indicator for countries and years, retaining missing observations.

    Requests are paginated by the API. Null values remain NaN so charts and
    summaries can distinguish missing observations from zero.
    """
    if not country_codes:
        raise ValueError("Select at least one country.")
    if start_year > end_year:
        raise ValueError("The start year must not be after the end year.")
    unknown_countries = sorted(set(country_codes) - COUNTRIES.keys())
    if unknown_countries:
        raise ValueError(f"Unknown country code(s): {', '.join(unknown_countries)}")
    if not indicator_code or not indicator_code.strip():
        raise ValueError("An indicator code is required.")

    client = session or requests
    country_path = ";".join(dict.fromkeys(country_codes))
    url = f"{WORLD_BANK_API_BASE}/country/{country_path}/indicator/{indicator_code}"
    params = {
        "format": "json",
        "date": f"{start_year}:{end_year}",
        "per_page": PAGE_SIZE,
        "page": 1,
    }
    rows: list[dict[str, Any]] = []

    while True:
        try:
            response = client.get(url, params=params, timeout=timeout)
            response.raise_for_status()
            payload = response.json()
        except requests.Timeout as exc:
            raise WorldBankAPIError("The World Bank API request timed out. Please try again.") from exc
        except requests.HTTPError as exc:
            status = exc.response.status_code if exc.response is not None else "unknown"
            raise WorldBankAPIError(
                f"The World Bank API returned HTTP {status}. Please try again later."
            ) from exc
        except ValueError as exc:
            raise WorldBankAPIError("The World Bank API returned invalid JSON.") from exc
        except requests.RequestException as exc:
            raise WorldBankAPIError(
                f"Could not connect to the World Bank API: {exc}"
            ) from exc

        observations, pages = _parse_payload(payload)
        rows.extend(
            _observation_to_row(item, indicator_code) for item in observations
        )
        current_page = int(params["page"])
        if current_page >= pages:
            break
        params["page"] = current_page + 1

    if not rows:
        return _empty_frame()

    result = pd.DataFrame.from_records(rows, columns=DATA_COLUMNS)
    result["country_code"] = result["country_code"].astype("string")
    result["country"] = result["country"].astype("string")
    result["indicator_code"] = result["indicator_code"].astype("string")
    result["year"] = pd.to_numeric(result["year"], errors="raise").astype("int64")
    result["value"] = pd.to_numeric(result["value"], errors="coerce").astype("float64")
    return result.sort_values(["country", "year"], kind="stable").reset_index(drop=True)

