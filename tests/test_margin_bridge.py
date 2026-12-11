import pandas as pd
import pytest

from marginpilot.analytics.margin_bridge import margin_bridge, period_aggregates


def frame(rows):
    return pd.DataFrame(
        rows, columns=["sku_id", "units", "net_price_lc", "eur_per_lc", "unit_cost_eur"]
    ).assign(region_id="R")


def test_hand_calculated_example():
    base = frame([("A", 10, 10, 1.0, 6), ("B", 10, 20, 1.0, 12), ("D", 5, 10, 1.0, 5)])
    current = frame([("A", 20, 11, 1.0, 6), ("B", 10, 20, 1.1, 13), ("N", 4, 10, 1.0, 7)])

    bridge = margin_bridge(base, current)

    assert bridge.margin_base == pytest.approx(145)
    assert bridge.margin_current == pytest.approx(202)
    assert bridge.effects == pytest.approx(
        {"volume": 60, "mix": -20, "price": 20, "fx": 20, "cost": -10, "new_items": 12, "discontinued": -25}
    )
    assert bridge.items.set_index("sku_id").mix.sum() == pytest.approx(-20)


def test_no_change_gives_zero_effects():
    base = frame([("A", 10, 10, 1.0, 6), ("B", 7, 20, 0.5, 4)])
    bridge = margin_bridge(base, base)
    assert all(v == pytest.approx(0) for v in bridge.effects.values())


def test_pure_fx_change_is_all_fx():
    base = frame([("A", 10, 10, 1.0, 6), ("B", 7, 20, 1.0, 4)])
    current = base.assign(eur_per_lc=0.8)
    bridge = margin_bridge(base, current)
    assert bridge.effects["fx"] == pytest.approx(bridge.change)
    assert bridge.effects["fx"] == pytest.approx(-(10 * 10 + 7 * 20) * 0.2)


def test_period_aggregates_preserve_margin(sales_eur):
    rows = sales_eur[sales_eur.quarter == "2025Q1"]
    agg = period_aggregates(rows)
    margin = (agg.units * (agg.net_price_lc * agg.eur_per_lc - agg.unit_cost_eur)).sum()
    assert margin == pytest.approx(rows.margin_eur.sum(), rel=1e-9)


def test_gt1_mix_and_cost_drive_the_margin_drop(sales_eur, dataset):
    gt = dataset.ground_truth["GT1_mix_and_cost"]
    scope = sales_eur[(sales_eur.region_id == gt["region_id"]) & (sales_eur.segment == gt["segment"])]
    base, current = (
        period_aggregates(scope[scope.quarter == q]) for q in (gt["base_quarter"], gt["current_quarter"])
    )

    bridge = margin_bridge(base, current)

    expected_change = (
        scope.loc[scope.quarter == gt["current_quarter"], "margin_eur"].sum()
        - scope.loc[scope.quarter == gt["base_quarter"], "margin_eur"].sum()
    )
    assert bridge.change == pytest.approx(expected_change, rel=1e-9)
    assert bridge.change < 0
    assert bridge.effects["mix"] < 0
    assert bridge.effects["cost"] < 0
    assert bridge.effects["mix"] + bridge.effects["cost"] < bridge.change
