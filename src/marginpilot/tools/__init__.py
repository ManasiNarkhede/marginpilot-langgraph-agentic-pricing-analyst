from langchain_core.tools import BaseTool

from marginpilot.tools.analytics_tools import (
    COST_ROLES,
    check_data_quality,
    detect_price_anomalies,
    estimate_price_elasticity,
    margin_bridge,
)
from marginpilot.tools.forecast_tool import forecast_demand
from marginpilot.tools.memory_tool import save_preferences
from marginpilot.tools.policy_tool import search_policies
from marginpilot.tools.sql_tools import get_schema, run_sql

ALL_TOOLS: list[BaseTool] = [
    get_schema,
    run_sql,
    forecast_demand,
    margin_bridge,
    estimate_price_elasticity,
    detect_price_anomalies,
    check_data_quality,
    search_policies,
    save_preferences,
]
COST_TOOLS = {margin_bridge.name, estimate_price_elasticity.name, detect_price_anomalies.name}


def tools_for_role(role: str) -> list[BaseTool]:
    """Tools the model is shown. Each tool also checks the role itself."""
    return [t for t in ALL_TOOLS if role in COST_ROLES or t.name not in COST_TOOLS]
