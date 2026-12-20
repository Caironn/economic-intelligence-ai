from __future__ import annotations

import requests
import pytest

from src.world_bank import WorldBankAPIError, fetch_indicator_data

INDICATOR = "NY.GDP.MKTP.KD.ZG"


class FakeResponse:
    def __init__(self, payload, status_code=200):
        self.payload = payload
        self.status_code = status_code

    def raise_for_status(self):
        if self.status_code >= 400:
            error = requests.HTTPError(f"HTTP {self.status_code}")
            error.response = self
            raise error

    def json(self):
        return self.payload


class FakeSession:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []

    def get(self, url, *, params, timeout):
        self.calls.append({"url": url, "params": dict(params), "timeout": timeout})
        return self.responses.pop(0)


def observation(country_code="SWE", country="Sweden", year="2023", value=1.5):
    return {
        "countryiso3code": country_code,
        "country": {"id": country_code, "value": country},
        "indicator": {"id": INDICATOR, "value": "GDP growth"},
        "date": year,
        "value": value,
    }


def test_fetch_parses_metadata_missing_values_and_numeric_types():
    session = FakeSession(
        [
            FakeResponse(
                [
                    {"page": 1, "pages": 1, "total": 2},
                    [observation(year="2022", value=None), observation(value="2.25")],
                ]
            )
        ]
    )

    data = fetch_indicator_data(["SWE"], INDICATOR, 2022, 2023, session=session)

    assert list(data.columns) == [
        "country_code",
        "country",
        "indicator_code",
        "year",
        "value",
    ]
    assert data["country_code"].tolist() == ["SWE", "SWE"]
    assert data["indicator_code"].tolist() == [INDICATOR, INDICATOR]
    assert data["year"].tolist() == [2022, 2023]
    assert data["value"].iloc[0] != data["value"].iloc[0]
    assert data["value"].iloc[1] == 2.25
    assert session.calls[0]["timeout"] > 0
    assert session.calls[0]["params"]["format"] == "json"


def test_fetch_follows_all_api_pages():
    session = FakeSession(
        [
            FakeResponse(
                [{"page": 1, "pages": 2}, [observation(year="2022", value=1)]]
            ),
            FakeResponse(
                [{"page": 2, "pages": 2}, [observation(year="2023", value=2)]]
            ),
        ]
    )

    data = fetch_indicator_data(["SWE"], INDICATOR, 2022, 2023, session=session)

    assert data["year"].tolist() == [2022, 2023]
    assert [call["params"]["page"] for call in session.calls] == [1, 2]


def test_empty_api_response_returns_typed_empty_frame():
    session = FakeSession([FakeResponse([{"page": 1, "pages": 0, "total": 0}, []])])

    data = fetch_indicator_data(["SWE"], INDICATOR, 2020, 2023, session=session)

    assert data.empty
    assert data["year"].dtype == "int64"
    assert data["value"].dtype == "float64"


def test_invalid_response_and_http_failure_are_clear_errors():
    with pytest.raises(WorldBankAPIError, match="invalid response"):
        fetch_indicator_data(
            ["SWE"], INDICATOR, 2020, 2023, session=FakeSession([FakeResponse({})])
        )

    with pytest.raises(WorldBankAPIError, match="HTTP 503"):
        fetch_indicator_data(
            ["SWE"],
            INDICATOR,
            2020,
            2023,
            session=FakeSession([FakeResponse([], status_code=503)]),
        )


def test_invalid_json_is_reported_as_a_response_error():
    class InvalidJsonResponse(FakeResponse):
        def json(self):
            raise ValueError("not JSON")

    with pytest.raises(WorldBankAPIError, match="invalid JSON"):
        fetch_indicator_data(
            ["SWE"], INDICATOR, 2020, 2023, session=FakeSession([InvalidJsonResponse(None)])
        )


def test_invalid_observation_is_rejected():
    bad = observation()
    bad["date"] = "year"
    session = FakeSession([FakeResponse([{"pages": 1}, [bad]])])

    with pytest.raises(WorldBankAPIError, match="invalid year"):
        fetch_indicator_data(["SWE"], INDICATOR, 2020, 2023, session=session)


def test_request_timeout_is_reported_as_an_api_error():
    class TimeoutSession:
        def get(self, url, *, params, timeout):
            raise requests.Timeout("timed out")

    with pytest.raises(WorldBankAPIError, match="timed out"):
        fetch_indicator_data(
            ["SWE"], INDICATOR, 2020, 2023, session=TimeoutSession()
        )


def test_request_parameters_are_validated_before_network_call():
    session = FakeSession([])
    with pytest.raises(ValueError, match="at least one"):
        fetch_indicator_data([], INDICATOR, 2020, 2023, session=session)
    with pytest.raises(ValueError, match="start year"):
        fetch_indicator_data(["SWE"], INDICATOR, 2023, 2020, session=session)
    assert session.calls == []

