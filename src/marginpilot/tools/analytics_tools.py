"""Tools over the deterministic analytics. They query fixed, parameterised SQL; the model never writes it."""

from typing import Annotated

import pandas as pd
from langchain_core.tools import tool
from langgraph.prebuilt import InjectedState

from marginpilot import warehouse
from marginpilot.analytics import margin_bridge as mb
from marginpilot.analytics.anomalies import MAX_DISCOUNT, Z_THRESHOLD, price_anomalies
from marginpilot.analytics.data_quality import run_checks
from marginpilot.analytics.elasticity import estimate_elasticity, simulate_price_change
from marginpilot.tools.results import require_role, tool_result

COST_ROLES = {"analyst", "approver"}
WHAT_IF_WEEKS = 13


def _as_list(value: str | None) -> list[str] | None:
    return [value] if value else None


@tool(response_format="content_and_artifact")
def margin_bridge(
    base_period: str,
    current_period: str,
    state: Annotated[dict, InjectedState],
    region: str | None = None,
    segment: str | None = None,
    brand_tier: str | None = None,
) -> tuple[str, dict]:
    """Explain why EUR margin changed between two periods, split into volume, mix, price, FX, cost,
    new items and discontinued items. Effects add up exactly to the change."""
    require_role(state, COST_ROLES)
    base_start, base_end = warehouse.period_bounds(base_period)
    curr_start, curr_end = warehouse.period_bounds(current_period)
    rows = warehouse.load_sales(
        _as_list(region),
        _as_list(segment),
        _as_list(brand_tier),
        min(base_start, curr_start),
        max(base_end, curr_end),
    )
    base = mb.period_aggregates(rows[rows.week.between(base_start, base_end)])
    current = mb.period_aggregates(rows[rows.week.between(curr_start, curr_end)])
    bridge = mb.margin_bridge(base, current)

    lines = [
        ("margin_base", bridge.margin_base),
        *bridge.effects.items(),
        ("margin_current", bridge.margin_current),
    ]
    table = pd.DataFrame(lines, columns=["item", "eur"])
    table["pct_of_base_margin"] = table.eur / bridge.margin_base * 100
    items = bridge.items.assign(total=bridge.items[["mix", "price", "fx", "cost"]].sum(axis=1))
    top = items.reindex(items.total.abs().sort_values(ascending=False).index).head(5)
    args = {
        "base_period": base_period,
        "current_period": current_period,
        "region": region,
        "segment": segment,
        "brand_tier": brand_tier,
    }
    note = f"Total change: {bridge.change:.2f} EUR."
    return tool_result("margin_bridge", args, {"bridge": table, "largest item contributions": top}, note)


@tool(response_format="content_and_artifact")
def estimate_price_elasticity(
    segment: str,
    state: Annotated[dict, InjectedState],
    region: str | None = None,
    brand_tier: str | None = None,
    price_change_pct: float | None = None,
) -> tuple[str, dict]:
    """Estimate own-price elasticity of units (log-log, fixed effects, all history) for a segment, optionally
    narrowed to a region and brand tier. With price_change_pct (e.g. 5 for +5%), also simulate units, revenue
    and margin over the last 13 weeks at the new price."""
    require_role(state, COST_ROLES)
    rows = warehouse.load_sales(_as_list(region), [segment], _as_list(brand_tier))
    est = estimate_elasticity(rows)
    estimate = pd.DataFrame(
        [
            ("elasticity", est.elasticity),
            ("ci95_low", est.ci_low),
            ("ci95_high", est.ci_high),
            ("promo_lift_pct", est.promo_lift * 100),
            ("observations", est.n_obs),
            ("excluded_price_anomalies", est.n_excluded_anomalies),
        ],
        columns=["metric", "value"],
    )
    sections = {"estimate": estimate}
    if price_change_pct is not None:
        recent = rows[rows.week > rows.week.max() - pd.Timedelta(weeks=WHAT_IF_WEEKS)]
        s = simulate_price_change(mb.period_aggregates(recent), est.elasticity, price_change_pct / 100)
        sections["price what-if, last 13 weeks"] = pd.DataFrame(
            [
                ("price_change_pct", price_change_pct),
                ("units_change_pct", s.units_change * 100),
                ("revenue_base_eur", s.revenue_base_eur),
                ("revenue_new_eur", s.revenue_new_eur),
                ("margin_base_eur", s.margin_base_eur),
                ("margin_new_eur", s.margin_new_eur),
                ("margin_change_eur", s.margin_change_eur),
            ],
            columns=["metric", "value"],
        )
    args = {
        "segment": segment,
        "region": region,
        "brand_tier": brand_tier,
        "price_change_pct": price_change_pct,
    }
    note = "ci95_low and ci95_high bound the 95% confidence interval of the elasticity."
    return tool_result("estimate_price_elasticity", args, sections, note)


@tool(response_format="content_and_artifact")
def detect_price_anomalies(
    state: Annotated[dict, InjectedState],
    period: str | None = None,
    region: str | None = None,
    segment: str | None = None,
) -> tuple[str, dict]:
    """Find suspicious prices (mis-keyed prices, discounts above 60%, net above list), most extreme first."""
    require_role(state, COST_ROLES)
    start, end = warehouse.period_bounds(period) if period else (None, None)
    rows = warehouse.load_sales(_as_list(region), _as_list(segment), None, start, end)
    found = price_anomalies(rows)
    args = {"period": period, "region": region, "segment": segment}
    note = (
        f"{len(found)} anomalies found. Rules: robust |z| above {Z_THRESHOLD:g}, "
        f"discount above {MAX_DISCOUNT:g} ({MAX_DISCOUNT:.0%}), net price not positive, "
        "net price above list price."
    )
    return tool_result("detect_price_anomalies", args, {"anomalies": found}, note)


@tool(response_format="content_and_artifact")
def check_data_quality(state: Annotated[dict, InjectedState]) -> tuple[str, dict]:
    """Run data-quality rules on the raw tables: duplicate loads, missing costs, discount range, prices,
    missing weeks, stale FX rates and unknown keys."""
    results = run_checks(warehouse.load_raw_tables())
    table = pd.DataFrame(
        [(r.id, r.passed, r.failed_count, r.description) for r in results],
        columns=["rule", "passed", "failed_rows", "description"],
    )
    samples = "\n".join(f"{r.id} sample: {r.sample[0]}" for r in results if r.sample)
    return tool_result("check_data_quality", {}, {"rules": table}, samples)
