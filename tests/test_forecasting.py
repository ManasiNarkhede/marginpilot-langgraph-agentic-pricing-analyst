import numpy as np
import pandas as pd
import pytest

from marginpilot.analytics import forecasting as fc

H = 12


@pytest.fixture(scope="module")
def series_and_exog(sales_eur, dataset):
    subset = sales_eur[sales_eur.region_id.isin(["EU-W", "UK"])]
    return fc.weekly_series(subset), fc.promo_share(dataset.promo_calendar, subset, dataset.dim_product)


@pytest.fixture(scope="module")
def backtest(series_and_exog):
    series, exog = series_and_exog
    return fc.backtest(series, exog, h=H, n_windows=2)


def test_score_hand_calculated():
    predictions = pd.DataFrame(
        {"unique_id": "A", "ds": [1, 2], "cutoff": 0, "y": [100.0, 50.0], "M": [110.0, 40.0]}
    )
    row = fc.score(predictions).iloc[0]
    assert row.wape == pytest.approx(20 / 150)
    assert row.bias == pytest.approx(0.0)
    assert row.mape == pytest.approx((0.1 + 0.2) / 2)


def test_interval_widths_hand_calculated():
    predictions = pd.DataFrame(
        {
            "unique_id": "A",
            "ds": range(5),
            "cutoff": 0,
            "y": [90.0, 100.0, 104.0, 120.0, 100.0],
            "Champ": [100.0] * 5,
            "Other": [0.0] * 5,
        }
    )
    champions = pd.DataFrame({"unique_id": ["A"], "champion": ["Champ"]})
    # errors sorted: 0, 0, 0.04, 0.10, 0.20; k = ceil((5 + 1) * level)
    assert fc.interval_widths(predictions, champions, level=0.5)["A"] == pytest.approx(0.04)  # k = 3
    assert fc.interval_widths(predictions, champions, level=0.8)["A"] == pytest.approx(0.20)  # k = 5


def test_weekly_series_has_no_gaps(series_and_exog, dataset):
    series, _ = series_and_exog
    assert series.groupby("unique_id").ds.diff().dropna().eq(pd.Timedelta(weeks=1)).all()
    missing_week = pd.Timestamp(dataset.ground_truth["GT4_data_quality"]["missing_week"])
    assert (series[series.unique_id.str.startswith("UK|")].ds == missing_week).any()


def test_promo_share_covers_the_forecast_horizon(series_and_exog):
    series, exog = series_and_exog
    assert exog.promo_share.between(0, 1).all()
    assert exog.ds.max() >= series.ds.max() + pd.Timedelta(weeks=H)


def test_backtest_scores_every_model(backtest, series_and_exog):
    series, _ = series_and_exog
    models = {fc.BASELINE, "MSTL", "AutoTheta", fc.LIGHTGBM, fc.ENSEMBLE}
    assert set(backtest.metrics.model) == models
    assert len(backtest.metrics) == len(models) * series.unique_id.nunique()
    p = backtest.predictions
    assert np.allclose(p[fc.ENSEMBLE], (p[fc.LIGHTGBM] + p.MSTL) / 2)


def test_same_season_window_covers_the_forecast_weeks_one_year_earlier(series_and_exog):
    series, exog = series_and_exog
    result = fc.backtest(series, exog, h=H, n_windows=2, step_size=fc.SEASON - H)
    first = result.predictions[result.predictions.cutoff == result.predictions.cutoff.min()].ds.unique()
    forecast_weeks = series.ds.max() + pd.to_timedelta(np.arange(1, H + 1), unit="W")
    assert (pd.DatetimeIndex(first) + pd.Timedelta(weeks=fc.SEASON)).equals(forecast_weeks)


def test_champions_never_lose_to_the_baseline(backtest):
    champions = backtest.champions
    assert (champions.wape <= champions.baseline_wape).all()
    assert champions.fallback.eq(champions.champion == fc.BASELINE).all()
    assert (~champions.fallback).any()
    assert champions.interval.between(0, 0.5).all() and (champions.interval > 0).all()


def test_forecast_uses_each_series_champion(backtest, series_and_exog):
    series, exog = series_and_exog
    result = fc.forecast(series, backtest.champions, exog, h=H)

    values = result.values
    assert values.groupby("unique_id").size().eq(H).all()
    assert (values.yhat >= 0).all()
    assert ((values.lo >= 0) & (values.lo <= values.yhat) & (values.yhat <= values.hi)).all()
    assert values.ds.min() == series.ds.max() + pd.Timedelta(weeks=1)
    chosen = values.drop_duplicates("unique_id").set_index("unique_id").model
    assert chosen.equals(backtest.champions.set_index("unique_id").champion.rename("model").loc[chosen.index])

    assert {"lag52", "promo_share"} <= set(result.drivers.index)
    assert np.isclose(result.drivers.iloc[0], result.drivers.max())
    assert all(fc.describe_feature(name) for name in result.drivers.index)  # every feature has plain words
    assert fc.describe_feature("lag52") == "change vs last year, 52 weeks earlier"
