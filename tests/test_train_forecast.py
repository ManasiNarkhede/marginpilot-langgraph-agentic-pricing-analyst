import mlflow
import pytest
from mlflow import MlflowClient

from marginpilot.analytics import forecasting as fc
from marginpilot.pipelines import train_forecast as tf


@pytest.fixture
def tracking(tmp_path):
    mlflow.set_tracking_uri(f"sqlite:///{(tmp_path / 'mlruns.db').as_posix()}")
    mlflow.create_experiment(tf.EXPERIMENT, artifact_location=(tmp_path / "artifacts").as_uri())
    yield
    mlflow.set_tracking_uri(None)


def test_first_run_is_promoted_and_equal_rerun_is_not(tracking, sales_eur, dataset):
    subset = sales_eur[sales_eur.region_id == "EU-W"]
    series = fc.weekly_series(subset)
    exog = fc.promo_share(dataset.promo_calendar, subset, dataset.dim_product)

    first = tf.train(series, exog, h=12, n_windows=1)
    second = tf.train(series, exog, h=12, n_windows=1)

    assert first.promoted
    assert not second.promoted
    champion = MlflowClient().get_model_version_by_alias(tf.MODEL_NAME, tf.ALIAS)
    assert champion.version == first.version
    assert set(first.overall.model) == {fc.BASELINE, "MSTL", "AutoTheta", fc.LIGHTGBM, fc.ENSEMBLE}

    model = mlflow.pyfunc.load_model(f"models:/{tf.MODEL_NAME}@{tf.ALIAS}")
    future = fc.future_exog(series, exog, h=4)
    predictions = model.predict(future)
    assert len(predictions) == 4 * series.unique_id.nunique()
