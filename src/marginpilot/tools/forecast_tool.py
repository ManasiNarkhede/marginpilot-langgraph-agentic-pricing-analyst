import pandas as pd
from langchain_core.tools import tool

from marginpilot import warehouse
from marginpilot.agent.forecast_graph import forecast_graph
from marginpilot.tools.results import tool_result

MAX_HORIZON = 26


@tool(response_format="content_and_artifact")
def forecast_demand(
    regions: list[str] | None = None, segments: list[str] | None = None, horizon_weeks: int = 12
) -> tuple[str, dict]:
    """Forecast weekly units per region and segment for the next horizon_weeks (1-26), compared with the same
    weeks last year. Each series uses the model that won its backtest (SeasonalNaive, MSTL, AutoTheta,
    LightGBM, or Ensemble = the average of LightGBM and MSTL). Weekly units come with an 80% range from
    backtest errors. Leave regions or segments empty for all. Regions run in parallel."""
    horizon = max(1, min(MAX_HORIZON, horizon_weeks))
    state = {"regions": regions or list(warehouse.REGIONS), "segments": segments, "horizon": horizon}
    results = forecast_graph.invoke({**state, "region_results": []})["region_results"]
    results.sort(key=lambda r: r["region"])  # parallel tasks finish in any order

    done = [r for r in results if r["summary"] is not None]
    empty = [r["region"] for r in results if r["summary"] is None]
    sections = {}
    if done:
        sections = {
            "forecast summary": pd.concat([r["summary"] for r in done], ignore_index=True),
            "weekly forecast": pd.concat([r["weekly"] for r in done], ignore_index=True).rename(
                columns={
                    "unique_id": "series",
                    "ds": "week",
                    "model": "champion",
                    "yhat": "units",
                    "lo": "units_low_80",
                    "hi": "units_high_80",
                }
            ),
            "lightgbm drivers": pd.concat([r["drivers"] for r in done], ignore_index=True),
        }
    note = f"No sales for the requested segments in: {', '.join(empty)}." if empty else ""
    args = {"regions": regions, "segments": segments, "horizon_weeks": horizon}
    return tool_result("forecast_demand", args, sections, note)
