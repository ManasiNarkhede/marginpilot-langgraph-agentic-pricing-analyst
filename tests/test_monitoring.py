import mlflow
import numpy as np
import pandas as pd
import pytest

from marginpilot.analytics import forecasting as fc
from marginpilot.analytics import monitoring
from marginpilot.pipelines import monitor_forecast as mf
from marginpilot.pipelines import train_forecast as tf

NEW_WEEKS = 12


def test_psi_is_near_zero_for_the_same_distribution_and_large_for_a_shift():
    rng = np.random.default_rng(0)
    reference = pd.Series(rng.normal(0, 1, 5000))
    assert monitoring.psi(reference, pd.Series(rng.normal(0, 1, 5000))) < 0.02
    assert monitoring.psi(reference, pd.Series(rng.normal(1, 1, 5000))) > monitoring.PSI_LIMIT


def test_check_flags_accuracy_loss_only_above_the_tolerance():
    actual = pd.DataFrame({"unique_id": "A", "ds": [1, 2], "y": [100.0, 100.0]})
    rows = pd.DataFrame({"discount_pct": [0.1, 0.2, 0.3] * 10, "net_price_eur": [50.0, 60.0, 70.0] * 10})

    def health(yhat: float) -> monitoring.Health:
        predicted = actual.drop(columns="y").assign(yhat=yhat)
        return monitoring.check(actual, predicted, backtest_wape=0.04, reference_rows=rows, recent_rows=rows)

    assert not health(104.5).retrain  # 4.5% <= 1.25 x 4% = 5%
    late = health(106.0)  # 6% > 5%
    assert late.retrain and late.live_wape == pytest.approx(0.06) and "live WAPE" in late.reasons[0]


@pytest.fixture
def tracking(tmp_path):
    mlflow.set_tracking_uri(f"sqlite:///{(tmp_path / 'mlruns.db').as_posix()}")
    for experiment in (tf.EXPERIMENT, mf.EXPERIMENT):
        mlflow.create_experiment(experiment, artifact_location=(tmp_path / "artifacts").as_uri())
    yield
    mlflow.set_tracking_uri(None)


def test_monitor_scores_new_weeks_and_flags_a_demand_drop(tracking, sales_eur, dataset):
    sales = sales_eur[sales_eur.region_id == "EU-W"].assign(
        net_price_eur=lambda d: d.net_price_lc * d.eur_per_lc
    )
    train_end = sales.week.max() - pd.Timedelta(weeks=NEW_WEEKS)
    history = sales[sales.week <= train_end]
    tf.train(
        fc.weekly_series(history),
        fc.promo_share(dataset.promo_calendar, history, dataset.dim_product),
        n_windows=1,
    )

    health = mf.monitor(sales, dataset.promo_calendar, dataset.dim_product)
    assert health.weeks == NEW_WEEKS
    assert 0 < health.live_wape < 0.15
    assert all(value < monitoring.PSI_LIMIT for value in health.psi.values())

    new = sales.week > train_end
    dropped = sales.assign(units=sales.units.where(~new, (sales.units * 0.7).round()))
    shocked = mf.monitor(dropped, dataset.promo_calendar, dataset.dim_product)
    assert shocked.retrain and any("live WAPE" in reason for reason in shocked.reasons)

    too_soon = sales[sales.week <= train_end + pd.Timedelta(weeks=mf.MIN_WEEKS - 1)]
    assert mf.monitor(too_soon, dataset.promo_calendar, dataset.dim_product) is None
    by_version = mf.monitor(sales, dataset.promo_calendar, dataset.dim_product, version=1)
    assert by_version.live_wape == pytest.approx(health.live_wape)
    runs = mlflow.search_runs(experiment_names=[mf.EXPERIMENT])
    assert len(runs) == 3 and sorted(runs["metrics.retrain"]) == [0, 0, 1]
