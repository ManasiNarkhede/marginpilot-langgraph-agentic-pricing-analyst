"""Checks that the generator plants each ground-truth scenario, using plain pandas only."""

import pandas as pd

from marginpilot.datagen.generate import generate


def test_dimensions(dataset):
    assert len(dataset.dim_region) == 6
    assert dataset.dim_product.sku_id.is_unique
    assert len(dataset.dim_product) == 200


def test_generation_is_deterministic(dataset):
    pd.testing.assert_frame_equal(generate().fact_sales, dataset.fact_sales)


def test_winter_tyres_only_in_winter_markets(sales_eur):
    winter_regions = set(sales_eur.loc[sales_eur.season_type == "winter", "region_id"])
    assert winter_regions == {"EU-W", "EU-N", "UK", "NA"}


def test_gt1_margin_falls_with_mix_shift_and_cost_rise(sales_eur, dataset):
    gt = dataset.ground_truth["GT1_mix_and_cost"]
    eu = sales_eur[(sales_eur.region_id == gt["region_id"]) & (sales_eur.segment == gt["segment"])]
    base, curr = (eu[eu.quarter == q] for q in (gt["base_quarter"], gt["current_quarter"]))

    assert curr.margin_eur.sum() < base.margin_eur.sum()

    def budget_share(df):
        return df.loc[df.brand_tier == "budget", "units"].sum() / df.units.sum()

    assert budget_share(curr) - budget_share(base) > 0.05

    cost_change = (
        curr.groupby("sku_id").unit_cost_eur.mean() / base.groupby("sku_id").unit_cost_eur.mean() - 1
    )
    assert 0.04 < cost_change.median() < 0.12


def test_gt2_brazil_units_up_but_eur_revenue_down(sales_eur, dataset):
    gt = dataset.ground_truth["GT2_brl_fx_shock"]
    br = sales_eur[sales_eur.region_id == gt["region_id"]]
    base, curr = (br[br.quarter == q] for q in (gt["base_quarter"], gt["current_quarter"]))
    assert curr.units.sum() > base.units.sum()
    assert curr.revenue_eur.sum() < base.revenue_eur.sum()


def test_gt3_pricing_errors_are_extreme(dataset):
    errors = pd.DataFrame(dataset.ground_truth["GT3_pricing_errors"]).assign(
        week=lambda d: pd.to_datetime(d.week)
    )
    assert len(errors) == 15
    rows = errors.merge(dataset.fact_sales, on=["week", "sku_id", "region_id"])
    assert len(rows) == 15

    typical = dataset.fact_sales.groupby(["sku_id", "region_id"]).net_price_lc.median().rename("typical")
    rows = rows.join(typical, on=["sku_id", "region_id"])
    x10 = rows[rows.kind == "price_x10"]
    assert (x10.net_price_lc > 5 * x10.typical).all()
    assert (rows.loc[rows.kind == "deep_discount", "discount_pct"] > 0.6).all()


def test_gt4_data_quality_defects(dataset):
    gt = dataset.ground_truth["GT4_data_quality"]
    fact = dataset.fact_sales

    assert fact.duplicated(["week", "sku_id", "region_id"]).sum() == gt["duplicate_rows"]
    assert fact.unit_cost_eur.isna().sum() == gt["null_cost_rows"]

    missing = fact[fact.week == gt["missing_week"]]
    assert gt["missing_region"] not in set(missing.region_id)
    assert len(set(missing.region_id)) == 5

    assert dataset.fx_rates.week.max() == pd.Timestamp(gt["fx_last_week"])
    assert fact.week.max() == pd.Timestamp(dataset.ground_truth["last_week"])


def test_promo_calendar_extends_into_the_future(dataset):
    assert dataset.promo_calendar.week.max() > dataset.fact_sales.week.max()
