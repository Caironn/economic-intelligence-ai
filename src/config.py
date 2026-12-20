"""Configuration for countries and indicators shown in the dashboard."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Indicator:
    code: str
    name: str
    unit: str
    is_percentage: bool = False


INDICATORS: dict[str, Indicator] = {
    "NY.GDP.MKTP.KD.ZG": Indicator(
        code="NY.GDP.MKTP.KD.ZG",
        name="GDP growth (annual %)",
        unit="%",
        is_percentage=True,
    ),
    "FP.CPI.TOTL.ZG": Indicator(
        code="FP.CPI.TOTL.ZG",
        name="Inflation, consumer prices (annual %)",
        unit="%",
        is_percentage=True,
    ),
    "SL.UEM.TOTL.ZS": Indicator(
        code="SL.UEM.TOTL.ZS",
        name="Unemployment, total (% of total labor force)",
        unit="%",
        is_percentage=True,
    ),
    "NY.GDP.PCAP.CD": Indicator(
        code="NY.GDP.PCAP.CD",
        name="GDP per capita (current US$)",
        unit="current US$",
    ),
}

COUNTRIES: dict[str, str] = {
    "SWE": "Sweden",
    "NOR": "Norway",
    "DNK": "Denmark",
    "FIN": "Finland",
    "DEU": "Germany",
    "GBR": "United Kingdom",
    "USA": "United States",
}

DEFAULT_COUNTRIES = ["SWE", "DEU", "USA"]
DEFAULT_INDICATOR = "NY.GDP.MKTP.KD.ZG"
WORLD_BANK_API_BASE = "https://api.worldbank.org/v2"
REQUEST_TIMEOUT_SECONDS = 20
PAGE_SIZE = 1000

