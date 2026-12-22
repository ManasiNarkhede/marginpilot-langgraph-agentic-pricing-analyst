"""Backtest the forecasting models, log everything to MLflow and promote the LightGBM model to the
`champion` alias only when its backtest WAPE beats the current champion.

Usage: uv run --env-file .env python -m marginpilot.pipelines.train_forecast [--train-end YYYY-MM-DD]
--train-end trains on history up to that week only, so the weeks after it can be monitored.
"""

import argparse
import math
from dataclasses import dataclass

import mlflow
import pandas as pd
from mlflow import MlflowClient
from mlflow.exceptions import MlflowException

from marginpilot.analytics import forecasting as fc
from marginpilot.config import get_settings
from marginpilot.db import connect, read_frame

EXPERIMENT = "marginpilot-forecasting"
MODEL_NAME = "marginpilot-demand-lightgbm"
ALIAS = "champion"
PROMOTION_METRIC = f"{fc.LIGHTGBM}_wape"


class LightGBMForecaster(mlflow.pyfunc.PythonModel):
    """Serves the fitted global LightGBM. Input: future rows (unique_id, ds, promo_share) for every series."""

    def __init__(self, mlf):
        self.mlf = mlf

    def predict(self, context, model_input: pd.DataFrame, params: dict | None = None) -> pd.DataFrame:
        h = model_input.groupby("unique_id").size().max()
        return self.mlf.predict(h=int(h), X_df=model_input)


@dataclass(frozen=True)
class TrainingResult:
    run_id: str
    version: int
    promoted: bool
    overall: pd.DataFrame  # model, wape, mape, bias


def train(series: pd.DataFrame, exog: pd.DataFrame, h: int = 12, n_windows: int = 4) -> TrainingResult:
    backtest = fc.backtest(series, exog, h=h, n_windows=n_windows)
    overall = fc.score(backtest.predictions, by=("model",))

    mlflow.set_experiment(EXPERIMENT)
    with mlflow.start_run() as run:
        mlflow.log_params(
            {
                "h": h,
                "n_windows": n_windows,
                "n_series": series.unique_id.nunique(),
                "train_end": series.ds.max().date().isoformat(),
            }
        )
        for row in overall.itertuples():
            mlflow.log_metrics(
                {f"{row.model}_wape": row.wape, f"{row.model}_mape": row.mape, f"{row.model}_bias": row.bias}
            )
        mlflow.log_table(backtest.metrics, "series_metrics.json")
        mlflow.log_table(backtest.champions, "champions.json")
        info = mlflow.pyfunc.log_model(
            name="model",
            python_model=LightGBMForecaster(fc.fit_lightgbm(series, exog)),
            registered_model_name=MODEL_NAME,
        )

    new_wape = float(overall.set_index("model").wape[fc.LIGHTGBM])
    promoted = new_wape < _champion_wape()
    if promoted:
        MlflowClient().set_registered_model_alias(MODEL_NAME, ALIAS, info.registered_model_version)
    return TrainingResult(run.info.run_id, int(info.registered_model_version), promoted, overall)


def _champion_wape() -> float:
    client = MlflowClient()
    try:
        current = client.get_model_version_by_alias(MODEL_NAME, ALIAS)
    except MlflowException:
        return math.inf
    return client.get_run(current.run_id).data.metrics[PROMOTION_METRIC]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-end", type=pd.Timestamp, help="last training week (default: all history)")
    train_end = parser.parse_args().train_end

    mlflow.set_tracking_uri(get_settings().mlflow_tracking_uri)
    with connect() as conn:
        sales = read_frame(conn, "SELECT week, sku_id, region_id, segment, units FROM v_sales_eur")
        promos = read_frame(conn, "SELECT week, sku_id, region_id FROM promo_calendar")
        products = read_frame(conn, "SELECT sku_id, segment FROM dim_product")
    if train_end is not None:
        sales = sales[pd.to_datetime(sales.week) <= train_end]

    result = train(fc.weekly_series(sales), fc.promo_share(promos, sales, products))
    print(result.overall.round(4).to_string(index=False))
    print(f"run {result.run_id}: version {result.version}, promoted to '{ALIAS}': {result.promoted}")


if __name__ == "__main__":
    main()
