import pytest

from marginpilot.analytics import forecasting as fc
from marginpilot.tools import forecast_demand

pytestmark = pytest.mark.usefixtures("memory_warehouse")


def call(**args):
    return forecast_demand.invoke(
        {"type": "tool_call", "id": "call-1", "name": forecast_demand.name, "args": args}
    )


def test_regions_are_forecast_in_parallel_and_summarised():
    message = call(regions=["UK", "EU-W"], segments=["Passenger"], horizon_weeks=4)

    summary = message.artifact["rows"]["forecast summary"]
    assert [row["series"] for row in summary] == ["EU-W|Passenger", "UK|Passenger"]
    for row in summary:
        assert row["champion"] in {fc.BASELINE, "MSTL", "AutoTheta", fc.LIGHTGBM, fc.ENSEMBLE}
        assert row["forecast_units"] > 0
        assert row["last_year_units"] > 0
        assert row["weekly_range_80_pct"] > 0
    for row in message.artifact["rows"]["weekly forecast"]:
        assert row["units_low_80"] <= row["units"] <= row["units_high_80"]
    assert len(message.artifact["rows"]["weekly forecast"]) == 2 * 4
    assert {row["region"] for row in message.artifact["rows"]["lightgbm drivers"]} == {"EU-W", "UK"}


def test_regions_without_sales_are_reported():
    message = call(regions=["UK"], segments=["Two-Wheeler"], horizon_weeks=4)
    assert "No sales for the requested segments in: UK" in message.content
    assert message.artifact["rows"] == {}


def test_horizon_is_capped():
    message = call(regions=["UK"], segments=["Two-Wheeler"], horizon_weeks=99)
    assert message.artifact["args"]["horizon_weeks"] == 26
