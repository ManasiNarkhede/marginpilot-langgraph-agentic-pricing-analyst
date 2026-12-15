"""Tools run through LangGraph's ToolNode against the in-memory dataset instead of Postgres."""

import pytest
from langchain_core.messages import AIMessage
from langgraph.graph import END, START, StateGraph
from langgraph.prebuilt import ToolNode

from marginpilot.agent.state import AgentState
from marginpilot.guards.grounding import check_grounding
from marginpilot.tools import ALL_TOOLS, tools_for_role

pytestmark = pytest.mark.usefixtures("memory_warehouse")

TOOLS_ONLY = (
    StateGraph(AgentState)
    .add_node("tools", ToolNode(ALL_TOOLS, handle_tool_errors=True))
    .add_edge(START, "tools")
    .add_edge("tools", END)
    .compile()
)


def call(name: str, args: dict, role: str = "analyst"):
    request = AIMessage("", tool_calls=[{"name": name, "args": args, "id": "call-1", "type": "tool_call"}])
    return TOOLS_ONLY.invoke({"messages": [request], "role": role})["messages"][-1]


def values(message, section: str, key: str) -> dict:
    return {row[key]: row for row in message.artifact["rows"][section]}


def test_margin_bridge_explains_gt1(dataset):
    gt = dataset.ground_truth["GT1_mix_and_cost"]
    args = {
        "base_period": "2024-Q3",
        "current_period": "2025Q3",
        "region": gt["region_id"],
        "segment": gt["segment"],
    }

    message = call("margin_bridge", args)

    assert message.status == "success"
    assert message.content.startswith(f"[{message.artifact['id']}] margin_bridge")
    bridge = values(message, "bridge", "item")
    assert bridge["mix"]["eur"] < 0
    assert bridge["cost"]["eur"] < 0
    assert bridge["margin_current"]["eur"] < bridge["margin_base"]["eur"]
    assert bridge["mix"]["eur"] in message.artifact["numbers"]
    # The total change appears only in the note; it must still count as a number the model was shown.
    change = round(bridge["margin_current"]["eur"] - bridge["margin_base"]["eur"], 2)
    assert any(abs(n - change) < 0.01 for n in message.artifact["numbers"])


def test_cost_tools_are_denied_to_viewers():
    message = call("margin_bridge", {"base_period": "2024Q3", "current_period": "2025Q3"}, role="viewer")
    assert message.status == "error"
    assert "may not use" in message.content
    assert "margin_bridge" not in {t.name for t in tools_for_role("viewer")}


def test_elasticity_with_price_what_if():
    args = {"segment": "Passenger", "region": "NA", "brand_tier": "budget", "price_change_pct": 5}
    message = call("estimate_price_elasticity", args)

    estimate = values(message, "estimate", "metric")
    elasticity = estimate["elasticity"]["value"]
    assert elasticity == pytest.approx(-2.0, abs=0.3)
    what_if = values(message, "price what-if, last 13 weeks", "metric")
    assert what_if["units_change_pct"]["value"] == pytest.approx((1.05**elasticity - 1) * 100, abs=0.5)

    # Found in real runs: "95% confidence interval" and "last 13 weeks" were rejected as untraced.
    result_id = message.artifact["id"]
    answer = f"Elasticity {elasticity:.2f} (95% confidence interval) over the last 13 weeks [{result_id}]"
    assert check_grounding(answer, [message.artifact]).ok


def test_anomalies_include_every_planted_error(dataset):
    message = call("detect_price_anomalies", {"period": "2026"})
    found = {(row["week"], row["sku_id"], row["region_id"]) for row in message.artifact["rows"]["anomalies"]}
    planted = {(e["week"], e["sku_id"], e["region_id"]) for e in dataset.ground_truth["GT3_pricing_errors"]}
    assert planted <= found

    # Found in real runs: the threshold, shown only in the reason text, was rejected as "60" and "0.60".
    answer = f"Discounts above 60% (above 0.60) were flagged [{message.artifact['id']}]"
    assert check_grounding(answer, [message.artifact]).ok


def test_data_quality_reports_duplicates(dataset):
    rules = values(call("check_data_quality", {}), "rules", "rule")
    assert rules["unique_key"]["failed_rows"] == dataset.ground_truth["GT4_data_quality"]["duplicate_rows"]
    assert rules["known_keys"]["passed"]


def test_run_sql_guards_then_executes():
    rejected = call("run_sql", {"sql": "DROP TABLE fact_sales"})
    assert rejected.status == "error"
    assert "read-only" in rejected.content

    accepted = call("run_sql", {"sql": "SELECT count(*) FROM v_sales_eur"})
    assert accepted.status == "success"
    assert "LIMIT 1000" in accepted.artifact["rows"]["rows"][0]["executed"]
