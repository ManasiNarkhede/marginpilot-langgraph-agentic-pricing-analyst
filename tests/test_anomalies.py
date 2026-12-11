import pandas as pd

from marginpilot.analytics.anomalies import KEY, price_anomalies


def test_gt3_pricing_errors_are_found_with_few_false_alarms(sales_eur, dataset):
    planted = pd.DataFrame(dataset.ground_truth["GT3_pricing_errors"]).assign(
        week=lambda d: pd.to_datetime(d.week)
    )

    found = price_anomalies(sales_eur)

    hits = planted.merge(found, on=KEY)
    assert len(hits) == len(planted)
    assert len(found) - len(hits) <= 3


def test_rules_flag_impossible_prices():
    rows = pd.DataFrame(
        {
            "week": pd.to_datetime(["2026-01-05"] * 3),
            "sku_id": ["A", "B", "C"],
            "region_id": "R",
            "list_price_lc": [100.0, 100.0, 100.0],
            "discount_pct": [0.1, 0.7, 0.0],
            "net_price_lc": [90.0, 30.0, 120.0],
            "promo_flag": False,
        }
    )
    reasons = price_anomalies(rows).set_index("sku_id").reason
    assert price_anomalies(rows[rows.sku_id == "A"]).empty
    assert "A" not in reasons
    assert "discount above 60%" in reasons["B"]
    assert "net price above list price" in reasons["C"]
