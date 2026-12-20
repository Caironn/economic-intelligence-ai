from __future__ import annotations

import json

import pandas as pd
import pytest
import requests

from src.config import COUNTRIES
from src.gemini_analyst import (
    GEMINI_MODEL,
    MAX_TOOL_CALLS,
    GeminiAnalystError,
    get_function_declarations,
    get_gemini_api_key,
    run_gemini_analyst,
)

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
        if isinstance(self.payload, Exception):
            raise self.payload
        return self.payload


class FakeSession:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []

    def post(self, url, *, headers, json, timeout):
        self.calls.append(
            {"url": url, "headers": headers, "json": json, "timeout": timeout}
        )
        response = self.responses.pop(0)
        if isinstance(response, Exception):
            raise response
        return response


def fake_world_bank_data(country_codes, indicator_code, start_year, end_year):
    source_values = {
        "SWE": {2020: -2.0, 2021: 5.0, 2022: 2.0},
        "DEU": {2020: -3.0, 2021: 3.0, 2022: 1.0},
        "USA": {2020: -2.2, 2021: 6.0, 2022: 2.1},
    }
    rows = [
        (code, COUNTRIES[code], indicator_code, year, value)
        for code in country_codes
        for year, value in source_values[code].items()
        if start_year <= year <= end_year
    ]
    return pd.DataFrame(
        rows,
        columns=["country_code", "country", "indicator_code", "year", "value"],
    )


def function_call(name, arguments, call_id="call-1"):
    return {
        "type": "function_call",
        "id": call_id,
        "name": name,
        "arguments": arguments,
    }


def valid_statistics_arguments():
    return {
        "country_codes": ["SWE", "DEU"],
        "indicator_code": INDICATOR,
        "start_year": 2020,
        "end_year": 2022,
    }


def test_tool_declarations_are_fixed_to_the_five_read_only_functions():
    declarations = get_function_declarations()

    assert [tool["name"] for tool in declarations] == [
        "get_indicator_data",
        "compare_countries",
        "calculate_statistics",
        "analyze_trends",
        "calculate_correlations",
    ]
    assert all(tool["type"] == "function" for tool in declarations)
    assert all(tool["parameters"]["type"] == "object" for tool in declarations)


def test_stateless_function_call_flow_is_grounded_and_visible():
    tool_args = valid_statistics_arguments()
    session = FakeSession(
        [
            FakeResponse(
                {"steps": [function_call("calculate_statistics", tool_args)]}
            ),
            FakeResponse(
                {
                    "steps": [
                        {
                            "type": "model_output",
                            "content": [
                                {
                                    "type": "text",
                                    "text": "GDP growth recovered in 2021.",
                                }
                            ],
                        }
                    ]
                }
            ),
        ]
    )
    fetches = []

    def fetcher(*args):
        fetches.append(args)
        return fake_world_bank_data(*args)

    result = run_gemini_analyst(
        "Compare Sweden and Germany's recovery.",
        "not-a-real-test-key",
        data_fetcher=fetcher,
        session=session,
        dashboard_context={
            "country_codes": ["SWE", "DEU"],
            "indicator_code": INDICATOR,
            "start_year": 2020,
            "end_year": 2022,
        },
    )

    assert result.model == GEMINI_MODEL == "gemini-3.5-flash-lite"
    assert result.answer == "GDP growth recovered in 2021."
    assert len(result.tool_executions) == 1
    assert result.tool_executions[0].name == "calculate_statistics"
    assert result.tool_executions[0].result["source"]["label"] == (
        "World Bank Indicators API v2"
    )
    assert "statistics" in result.tool_executions[0].result
    assert len(fetches) == 1

    first_request, second_request = [call["json"] for call in session.calls]
    assert first_request["model"] == GEMINI_MODEL
    assert first_request["store"] is False
    assert first_request["generation_config"]["max_output_tokens"] == 768
    assert first_request["input"].startswith("Current dashboard controls")
    assert second_request["store"] is False
    assert "api-key" not in json.dumps(first_request).lower()
    assert all(
        call["headers"]["x-goog-api-key"] == "not-a-real-test-key"
        for call in session.calls
    )

    history = second_request["input"]
    assert history[0]["type"] == "user_input"
    assert history[1]["type"] == "function_call"
    function_result = history[2]
    assert function_result["type"] == "function_result"
    assert function_result["call_id"] == "call-1"
    returned_result = json.loads(function_result["result"][0]["text"])
    assert returned_result["source"]["url"].startswith(
        "https://api.worldbank.org/v2/"
    )
    assert [tool["name"] for tool in second_request["tools"]] == [
        tool["name"] for tool in first_request["tools"]
    ]


@pytest.mark.parametrize(
    ("name", "arguments", "expected_key"),
    [
        ("get_indicator_data", valid_statistics_arguments(), "observations"),
        (
            "compare_countries",
            {
                "country_codes": ["SWE", "DEU"],
                "indicator_code": INDICATOR,
                "year": 2021,
            },
            "comparison",
        ),
        (
            "calculate_statistics",
            valid_statistics_arguments(),
            "first_to_last_changes",
        ),
        (
            "analyze_trends",
            {**valid_statistics_arguments(), "rolling_window": 2},
            "recent_trends",
        ),
        (
            "calculate_correlations",
            {**valid_statistics_arguments(), "min_periods": 2},
            "pairwise_correlations",
        ),
    ],
)
def test_each_allowlisted_function_returns_world_bank_backed_results(
    name, arguments, expected_key
):
    session = FakeSession(
        [
            FakeResponse({"steps": [function_call(name, arguments)]}),
            FakeResponse(
                {
                    "steps": [
                        {
                            "type": "model_output",
                            "content": [{"type": "text", "text": "Based on the data."}],
                        }
                    ]
                }
            ),
        ]
    )

    response = run_gemini_analyst(
        "Analyze the selected economic data.",
        "not-a-real-test-key",
        data_fetcher=fake_world_bank_data,
        session=session,
    )
    result_step = session.calls[1]["json"]["input"][-1]
    tool_result = json.loads(result_step["result"][0]["text"])

    assert response.tool_executions[0].name == name
    assert expected_key in tool_result
    assert tool_result["source"]["label"] == "World Bank Indicators API v2"
    if name == "compare_countries":
        assert tool_result["comparison"][0]["difference_unit"] == (
            "percentage points"
        )
    if name == "analyze_trends":
        assert tool_result["recent_trends"][1]["change_unit"] == (
            "percentage points"
        )


def test_unknown_tool_and_extra_arguments_are_rejected_before_fetching():
    session = FakeSession(
        [
            FakeResponse(
                {"steps": [function_call("execute_python", {"code": "print(1)"})]}
            )
        ]
    )
    fetches = []

    with pytest.raises(GeminiAnalystError, match="outside the allowed tool list"):
        run_gemini_analyst(
            "Run some code.",
            "not-a-real-test-key",
            data_fetcher=lambda *args: fetches.append(args),
            session=session,
        )
    assert fetches == []

    extra_args = {**valid_statistics_arguments(), "query": "anything"}
    session = FakeSession(
        [
            FakeResponse(
                {"steps": [function_call("calculate_statistics", extra_args)]}
            )
        ]
    )
    with pytest.raises(GeminiAnalystError, match="exactly"):
        run_gemini_analyst(
            "Calculate statistics.",
            "not-a-real-test-key",
            data_fetcher=lambda *args: fetches.append(args),
            session=session,
        )
    assert fetches == []


def test_tool_call_and_year_range_limits_are_enforced():
    too_many_calls = [
        function_call(
            "calculate_statistics",
            valid_statistics_arguments(),
            call_id=f"call-{index}",
        )
        for index in range(MAX_TOOL_CALLS + 1)
    ]
    session = FakeSession([FakeResponse({"steps": too_many_calls})])
    fetches = []
    with pytest.raises(GeminiAnalystError, match="limited to"):
        run_gemini_analyst(
            "Run tools.",
            "not-a-real-test-key",
            data_fetcher=lambda *args: fetches.append(args),
            session=session,
        )
    assert fetches == []

    long_range_args = {
        **valid_statistics_arguments(),
        "start_year": 1960,
        "end_year": 1980,
    }
    session = FakeSession(
        [
            FakeResponse(
                {
                    "steps": [
                        function_call("calculate_statistics", long_range_args)
                    ]
                }
            )
        ]
    )
    with pytest.raises(GeminiAnalystError, match="limited to 20"):
        run_gemini_analyst(
            "Calculate a long history.",
            "not-a-real-test-key",
            data_fetcher=lambda *args: fetches.append(args),
            session=session,
        )
    assert fetches == []


def test_total_tool_result_size_is_bounded():
    arguments = {
        "country_codes": list(COUNTRIES),
        "indicator_code": INDICATOR,
        "start_year": 2007,
        "end_year": 2026,
    }
    calls = [
        function_call("get_indicator_data", arguments, call_id=f"call-{index}")
        for index in range(MAX_TOOL_CALLS)
    ]
    session = FakeSession([FakeResponse({"steps": calls})])
    fetches = []

    def fetcher(country_codes, indicator_code, start_year, end_year):
        fetches.append(country_codes)
        return pd.DataFrame(
            [
                (code, COUNTRIES[code], indicator_code, year, float(year))
                for code in country_codes
                for year in range(start_year, end_year + 1)
            ],
            columns=[
                "country_code",
                "country",
                "indicator_code",
                "year",
                "value",
            ],
        )

    with pytest.raises(GeminiAnalystError, match="total tool-result size limit"):
        run_gemini_analyst(
            "Return a lot of observations.",
            "not-a-real-test-key",
            data_fetcher=fetcher,
            session=session,
        )
    assert len(fetches) == 1


def test_mismatching_world_bank_metadata_is_rejected():
    invalid_data = pd.DataFrame(
        [("SWE", "Germany", INDICATOR, 2021, 2.0)],
        columns=["country_code", "country", "indicator_code", "year", "value"],
    )
    session = FakeSession(
        [
            FakeResponse(
                {
                    "steps": [
                        function_call(
                            "get_indicator_data", valid_statistics_arguments()
                        )
                    ]
                }
            )
        ]
    )

    with pytest.raises(GeminiAnalystError, match="mismatching country metadata"):
        run_gemini_analyst(
            "Fetch data.",
            "not-a-real-test-key",
            data_fetcher=lambda *args: invalid_data,
            session=session,
        )


def test_no_key_and_no_tool_response_fail_closed_without_network():
    assert get_gemini_api_key(None) is None
    assert get_gemini_api_key({}) is None
    assert get_gemini_api_key({"GEMINI_API_KEY": "  "}) is None
    assert get_gemini_api_key({"GEMINI_API_KEY": "  local-test  "}) == "local-test"

    session = FakeSession([])
    with pytest.raises(GeminiAnalystError, match="not configured"):
        run_gemini_analyst("What happened?", None, session=session)
    assert session.calls == []

    session = FakeSession([FakeResponse({"steps": [{"type": "model_output"}], "output_text": "Unsupported claim."})])
    with pytest.raises(GeminiAnalystError, match="no analytical tool results"):
        run_gemini_analyst(
            "Make a claim without using data.",
            "not-a-real-test-key",
            session=session,
        )


@pytest.mark.parametrize(
    ("response", "error"),
    [
        (requests.Timeout("timeout"), "timed out"),
        (FakeResponse({"error": "no steps"}), "malformed interaction"),
        (FakeResponse(ValueError("invalid JSON")), "invalid JSON"),
        (FakeResponse({"message": "quota"}, status_code=429), "quota"),
    ],
)
def test_gemini_timeout_http_and_malformed_response_errors(response, error):
    with pytest.raises(GeminiAnalystError, match=error):
        run_gemini_analyst(
            "Please analyze this.",
            "not-a-real-test-key",
            session=FakeSession([response]),
        )
