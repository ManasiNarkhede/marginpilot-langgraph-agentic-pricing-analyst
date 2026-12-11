import pandas as pd
import pytest

from marginpilot.analytics.elasticity import estimate_elasticity, simulate_price_change


@pytest.mark.parametrize("tier", ["premium", "mid", "budget"])
def test_gt6_recovers_true_elasticity(sales_eur, dataset, tier):
    truth = dataset.ground_truth["elasticity_by_tier"][tier]
    result = estimate_elasticity(sales_eur[sales_eur.brand_tier == tier])
    assert result.elasticity == pytest.approx(truth, abs=0.15)
    assert result.ci_low < result.elasticity < result.ci_high


def test_promo_lift_is_recovered(sales_eur):
    result = estimate_elasticity(sales_eur[sales_eur.brand_tier == "mid"])
    assert result.promo_lift == pytest.approx(0.15, abs=0.05)


def test_too_few_observations_raises(sales_eur):
    with pytest.raises(ValueError, match="observations"):
        estimate_elasticity(sales_eur.head(50))


def test_price_what_if_hand_calculated():
    agg = pd.DataFrame(
        {"units": [100.0], "net_price_lc": [10.0], "eur_per_lc": [1.0], "unit_cost_eur": [6.0]}
    )
    scenario = simulate_price_change(agg, elasticity=-2.0, price_change=0.05)
    units_factor = 1.05**-2
    assert scenario.units_change == pytest.approx(units_factor - 1)
    assert scenario.revenue_new_eur == pytest.approx(1000 * 1.05 * units_factor)
    assert scenario.margin_base_eur == pytest.approx(400)
    assert scenario.margin_new_eur == pytest.approx((1050 - 600) * units_factor)
