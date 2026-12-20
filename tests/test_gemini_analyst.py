from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pandas as pd
import pytest

from src import gemini_analyst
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
TEST_API_KEY = "not-a-real-test-key"


@dataclass
class FakeCall:
    name: str
    args: Any


class FakeContent:
    def __init__(self, parts):
        self.parts = parts

    def model_dump(self, *, mode, by_alias, exclude_none):
        assert (mode, by_alias, exclude_none) == ("json", True, True)
        return {"role": "model", "parts": self.parts}


class FakeResponse:
    def __init__(self, *, calls=(), text=None, content=None):
        self.function_calls = list(calls)
        self.text = text
        self.candidates = (
            [type("Candidate", (), {"content": FakeContent(content or [])})()]
            if calls
            else []
        )


class FakeModel:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []

    def generate_content(self, **kwargs):
        self.calls.append(kwargs)
        response = self.responses.pop(0)
        if isinstance(response, Exception):
            raise response
        return response


class FakeClient:
    def __init__(self, responses):
        self.models = FakeModel(responses)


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


def function_call(name, arguments):
    return FakeCall(name=name, args=arguments)


def statistics_arguments():
    return {
        "country_codes": ["SWE", "DEU"],
        "indicator_code": INDICATOR,
        "start_year": 2020,
        "end_year": 2022,
    }


def content_parts(response):
    return response.candidates[0].content.parts


def test_tool_declarations_use_genai_schema_for_only_fixed_read_only_functions():
    declarations = get_function_declarations()

    assert [tool["name"] for tool in declarations] == [
        "get_indicator_data",
        "compare_countries",
        "calculate_statistics",
        "analyze_trends",
        "calculate_correlations",
    ]
    assert all("type" not in tool for tool in declarations)
    assert all(tool["parameters"]["type"] == "OBJECT" for tool in declarations)
    assert all(
        prop["type"] in {"ARRAY", "INTEGER", "STRING"}
        for tool in declarations
        for prop in tool["parameters"]["properties"].values()
    )


def test_generate_content_multi_round_flow_sends_model_and_function_response():
    args = statistics_arguments()
    model_response = FakeResponse(
        calls=[function_call("calculate_statistics", args)],
        content=[{"function_call": {"name": "calculate_statistics", "args": args}}],
    )
    client = FakeClient([model_response, FakeResponse(text="GDP growth recovered in 2021.")])
    fetches = []

    def fetcher(*fetch_args):
        fetches.append(fetch_args)
        return fake_world_bank_data(*fetch_args)

    result = run_gemini_analyst(
        "Compare Sweden and Germany's recovery.",
        TEST_API_KEY,
        data_fetcher=fetcher,
        client=client,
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
    assert len(fetches) == 1

    first, second = client.models.calls
    assert first["model"] == GEMINI_MODEL
    assert first["contents"][0].startswith("Current dashboard controls")
    config = first["config"].model_dump(mode="json", exclude_none=True)
    assert config["system_instruction"] == gemini_analyst.SYSTEM_INSTRUCTION
    assert config["temperature"] == 0.2
    assert config["max_output_tokens"] == 512
    assert [tool["name"] for tool in config["tools"][0]["function_declarations"]] == [
        tool["name"] for tool in get_function_declarations()
    ]
    assert second["contents"][0] == first["contents"][0]
    assert second["contents"][1] == {
        "role": "model",
        "parts": [
            {"function_call": {"name": "calculate_statistics", "args": args}}
        ],
    }
    function_response = second["contents"][2]
    assert function_response["role"] == "user"
    assert function_response["parts"][0]["function_response"]["name"] == (
        "calculate_statistics"
    )
    returned_result = function_response["parts"][0]["function_response"]["response"][
        "result"
    ]
    assert returned_result["source"]["url"].startswith(
        "https://api.worldbank.org/v2/"
    )


@pytest.mark.parametrize(
    ("name", "arguments", "expected_key"),
    [
        ("get_indicator_data", statistics_arguments(), "observations"),
        (
            "compare_countries",
            {
                "country_codes": ["SWE", "DEU"],
                "indicator_code": INDICATOR,
                "year": 2021,
            },
            "comparison",
        ),
        ("calculate_statistics", statistics_arguments(), "first_to_last_changes"),
        (
            "analyze_trends",
            {**statistics_arguments(), "rolling_window": 2},
            "recent_trends",
        ),
        (
            "calculate_correlations",
            {**statistics_arguments(), "min_periods": 2},
            "pairwise_correlations",
        ),
    ],
)
def test_each_allowlisted_function_returns_world_bank_backed_results(
    name, arguments, expected_key
):
    client = FakeClient(
        [
            FakeResponse(
                calls=[function_call(name, arguments)],
                content=[{"function_call": {"name": name, "args": arguments}}],
            ),
            FakeResponse(text="Based on the data."),
        ]
    )

    response = run_gemini_analyst(
        "Analyze the selected economic data.",
        TEST_API_KEY,
        data_fetcher=fake_world_bank_data,
        client=client,
    )
    tool_result = client.models.calls[1]["contents"][2]["parts"][0][
        "function_response"
    ]["response"]["result"]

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
    fetches = []
    client = FakeClient(
        [
            FakeResponse(
                calls=[function_call("execute_python", {"code": "print(1)"})],
                content=[{"function_call": {"name": "execute_python"}}],
            )
        ]
    )
    with pytest.raises(GeminiAnalystError, match="outside the allowed tool list"):
        run_gemini_analyst(
            "Run some code.",
            TEST_API_KEY,
            data_fetcher=lambda *args: fetches.append(args),
            client=client,
        )
    assert not fetches

    extra_args = {**statistics_arguments(), "query": "anything"}
    client = FakeClient(
        [
            FakeResponse(
                calls=[function_call("calculate_statistics", extra_args)],
                content=[{"function_call": {"name": "calculate_statistics"}}],
            )
        ]
    )
    with pytest.raises(GeminiAnalystError, match="exactly"):
        run_gemini_analyst(
            "Calculate statistics.",
            TEST_API_KEY,
            data_fetcher=lambda *args: fetches.append(args),
            client=client,
        )
    assert not fetches


def test_tool_call_and_year_range_limits_are_enforced():
    too_many = [
        function_call("calculate_statistics", statistics_arguments())
        for _ in range(MAX_TOOL_CALLS + 1)
    ]
    client = FakeClient([FakeResponse(calls=too_many, content=[{"function_call": {}}])])
    fetches = []
    with pytest.raises(GeminiAnalystError, match="limited to"):
        run_gemini_analyst(
            "Run tools.",
            TEST_API_KEY,
            data_fetcher=lambda *args: fetches.append(args),
            client=client,
        )
    assert not fetches

    long_range = {
        **statistics_arguments(),
        "start_year": 1960,
        "end_year": 1980,
    }
    client = FakeClient(
        [
            FakeResponse(
                calls=[function_call("calculate_statistics", long_range)],
                content=[{"function_call": {}}],
            )
        ]
    )
    with pytest.raises(GeminiAnalystError, match="limited to 20"):
        run_gemini_analyst(
            "Calculate a long history.",
            TEST_API_KEY,
            data_fetcher=lambda *args: fetches.append(args),
            client=client,
        )
    assert not fetches


def test_total_tool_result_size_is_bounded():
    arguments = {
        "country_codes": list(COUNTRIES),
        "indicator_code": INDICATOR,
        "start_year": 2007,
        "end_year": 2026,
    }
    calls = [
        function_call("get_indicator_data", arguments)
        for _ in range(MAX_TOOL_CALLS)
    ]
    client = FakeClient([FakeResponse(calls=calls, content=[{"function_call": {}}])])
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
            TEST_API_KEY,
            data_fetcher=fetcher,
            client=client,
        )
    assert len(fetches) == 1


def test_mismatching_world_bank_metadata_is_rejected():
    invalid_data = pd.DataFrame(
        [("SWE", "Germany", INDICATOR, 2021, 2.0)],
        columns=["country_code", "country", "indicator_code", "year", "value"],
    )
    client = FakeClient(
        [
            FakeResponse(
                calls=[
                    function_call(
                        "get_indicator_data", statistics_arguments()
                    )
                ],
                content=[{"function_call": {}}],
            )
        ]
    )

    with pytest.raises(GeminiAnalystError, match="mismatching country metadata"):
        run_gemini_analyst(
            "Fetch data.",
            TEST_API_KEY,
            data_fetcher=lambda *args: invalid_data,
            client=client,
        )


def test_no_key_and_no_tool_response_fail_closed_without_network():
    assert get_gemini_api_key(None) is None
    assert get_gemini_api_key({}) is None
    assert get_gemini_api_key({"GEMINI_API_KEY": "  "}) is None
    assert get_gemini_api_key({"GEMINI_API_KEY": "  local-test  "}) == "local-test"

    with pytest.raises(GeminiAnalystError, match="not configured"):
        run_gemini_analyst("What happened?", None)

    client = FakeClient([FakeResponse(text="Unsupported claim.")])
    with pytest.raises(GeminiAnalystError, match="no analytical tool results"):
        run_gemini_analyst(
            "Make a claim without using data.",
            TEST_API_KEY,
            client=client,
        )


def test_sdk_provider_error_exposes_diagnostic_but_redacts_credentials():
    class FakeProviderError(Exception):
        code = 400
        status = "INVALID_ARGUMENT"
        message = f"Invalid tool schema; key={TEST_API_KEY}"

    client = FakeClient([FakeProviderError("provider detail")])
    with pytest.raises(GeminiAnalystError) as error:
        run_gemini_analyst(
            "Analyze this.",
            TEST_API_KEY,
            client=client,
        )
    message = str(error.value)
    assert "HTTP 400" in message
    assert "INVALID_ARGUMENT" in message or "Invalid tool schema" in message
    assert "[redacted API key]" in message
    assert TEST_API_KEY not in message


def test_sdk_client_configuration_uses_timeout_and_single_attempt(monkeypatch):
    client = FakeClient([FakeResponse(text="Answer after verified data.")])
    captured = {}

    class ClientFactory:
        def __new__(cls, *, api_key, http_options):
            captured["api_key"] = api_key
            captured["http_options"] = http_options
            return ClientContext(client)

    class ClientContext:
        def __init__(self, sdk_client):
            self.sdk_client = sdk_client

        def __enter__(self):
            return self.sdk_client

        def __exit__(self, *_):
            return False

    monkeypatch.setattr(gemini_analyst.genai, "Client", ClientFactory)
    with pytest.raises(GeminiAnalystError, match="no analytical tool results"):
        run_gemini_analyst("Analyze this.", TEST_API_KEY, data_fetcher=fake_world_bank_data)

    assert captured["api_key"] == TEST_API_KEY
    http_options = captured["http_options"].model_dump(mode="python", exclude_none=True)
    assert http_options["timeout"] == gemini_analyst.GEMINI_TIMEOUT_SECONDS * 1000
    assert http_options["retry_options"]["attempts"] == 1


def test_malformed_function_call_content_is_reported():
    class NoContentResponse:
        function_calls = [function_call("calculate_statistics", statistics_arguments())]
        candidates = []

    client = FakeClient([NoContentResponse()])
    with pytest.raises(GeminiAnalystError, match="without candidate content"):
        run_gemini_analyst(
            "Analyze this.",
            TEST_API_KEY,
            data_fetcher=fake_world_bank_data,
            client=client,
        )
