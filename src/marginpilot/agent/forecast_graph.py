"""Forecast subgraph: one task per region, run in parallel with Send and merged by a reducer.

START --Send per region--> forecast_region (x N, in parallel) --> END
"""

import operator
from typing import Annotated, TypedDict

import pandas as pd
from langgraph.graph import END, START, StateGraph
from langgraph.types import RetryPolicy, Send

from marginpilot import warehouse
from marginpilot.analytics import forecasting as fc

BACKTEST_WINDOWS = 2
SAME_WEEKS_LAST_YEAR = pd.Timedelta(weeks=52)


class ForecastState(TypedDict):
    regions: list[str]
    segments: list[str] | None
    horizon: int
    region_results: Annotated[list[dict], operator.add]


class RegionTask(TypedDict):
    region: str
    segments: list[str] | None
    horizon: int


def fan_out(state: ForecastState) -> list[Send]:
    return [
        Send(
            "forecast_region", {"region": region, "segments": state["segments"], "horizon": state["horizon"]}
        )
        for region in state["regions"]
    ]


def forecast_region(task: RegionTask) -> dict:
    region, h = task["region"], task["horizon"]
    rows = warehouse.load_sales(regions=[region], segments=task["segments"])
    if rows.empty:
        return {"region_results": [{"region": region, "summary": None}]}

    series = fc.weekly_series(rows)
    exog = fc.promo_share(warehouse.load_promo_calendar([region]), rows, warehouse.load_products())
    # Two windows: the latest h weeks, and the weeks being forecast one year earlier, so model choice and
    # ranges also reflect the coming season (h <= 26, so the windows never overlap).
    backtest = fc.backtest(series, exog, h=h, n_windows=BACKTEST_WINDOWS, step_size=fc.SEASON - h)
    result = fc.forecast(series, backtest.champions, exog, h=h)
    drivers = result.drivers.head(3).rename_axis("feature").reset_index(name="mean_abs_shap")
    drivers["meaning"] = drivers.feature.map(fc.describe_feature)
    return {
        "region_results": [
            {
                "region": region,
                "summary": _summary(series, backtest.champions, result.values),
                "weekly": result.values,
                "drivers": drivers.assign(region=region),
            }
        ]
    }


def _summary(series: pd.DataFrame, champions: pd.DataFrame, values: pd.DataFrame) -> pd.DataFrame:
    first, last = values.ds.min(), values.ds.max()
    window = series.ds.between(first - SAME_WEEKS_LAST_YEAR, last - SAME_WEEKS_LAST_YEAR)
    summary = champions.set_index("unique_id").assign(
        forecast_units=values.groupby("unique_id").yhat.sum(),
        last_year_units=series[window].groupby("unique_id").y.sum(),
    )
    summary["change_vs_last_year_pct"] = (summary.forecast_units / summary.last_year_units - 1) * 100
    summary["backtest_wape_pct"] = summary.wape * 100
    summary["baseline_wape_pct"] = summary.baseline_wape * 100
    summary["weekly_range_80_pct"] = summary.interval * 100  # +/- per week; not a range for the total
    columns = [
        "champion",
        "backtest_wape_pct",
        "baseline_wape_pct",
        "weekly_range_80_pct",
        "forecast_units",
        "last_year_units",
        "change_vs_last_year_pct",
    ]
    return summary[columns].rename_axis("series").reset_index()


forecast_graph = (
    StateGraph(ForecastState)
    .add_node("forecast_region", forecast_region, retry_policy=RetryPolicy(max_attempts=2))
    .add_conditional_edges(START, fan_out, ["forecast_region"])
    .add_edge("forecast_region", END)
    .compile(checkpointer=False)  # holds DataFrames; runs inside a tool call, not checkpointed
)
