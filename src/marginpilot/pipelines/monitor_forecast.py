"""Check the `champion` forecast model (or a given registered version) against the weeks that arrived after
its training data, log the result to MLflow and say whether to retrain.

Usage: uv run --env-file .env python -m marginpilot.pipelines.monitor_forecast [--version N]
"""

import argparse

import mlflow
import pandas as pd
from mlflow import MlflowClient

from marginpilot.analytics import forecasting as fc
from marginpilot.analytics import monitoring
from marginpilot.config import get_settings
from marginpilot.db import connect, read_frame
from marginpilot.pipelines.train_forecast import ALIAS, MODEL_NAME, PROMOTION_METRIC

EXPERIMENT = "marginpilot-monitoring"
MIN_WEEKS = 4
REFERENCE = pd.Timedelta(weeks=52)


def monitor(
    sales: pd.DataFrame, promos: pd.DataFrame, products: pd.DataFrame, version: int | None = None
) -> monitoring.Health | None:
    """sales: v_sales_eur rows with week, sku_id, region_id, segment, units, discount_pct, net_price_eur.
    Checks the champion unless a registered version is given. Returns None when fewer than MIN_WEEKS new
    weeks exist since the model's training data ended."""
    client = MlflowClient()
    if version is None:
        version = client.get_model_version_by_alias(MODEL_NAME, ALIAS)
    else:
        version = client.get_model_version(MODEL_NAME, str(version))
    run = client.get_run(version.run_id)
    train_end = pd.Timestamp(run.data.params["train_end"])

    sales = sales.assign(week=pd.to_datetime(sales.week))
    series = fc.weekly_series(sales)
    history, new = series[series.ds <= train_end], series[series.ds > train_end]
    weeks = new.ds.nunique()
    if weeks < MIN_WEEKS:
        return None

    model = mlflow.pyfunc.load_model(f"models:/{MODEL_NAME}/{version.version}")
    future = fc.future_exog(history, fc.promo_share(promos, sales, products), h=weeks)
    predicted = model.predict(future).rename(columns={fc.LIGHTGBM: "yhat"})
    health = monitoring.check(
        new,
        predicted,
        backtest_wape=run.data.metrics[PROMOTION_METRIC],
        reference_rows=sales[sales.week.between(train_end - REFERENCE, train_end, inclusive="right")],
        recent_rows=sales[sales.week > train_end],
    )

    mlflow.set_experiment(EXPERIMENT)
    with mlflow.start_run():
        mlflow.log_params({"champion_version": version.version, "train_end": train_end.date().isoformat()})
        mlflow.log_metrics(
            {
                "weeks": health.weeks,
                "live_wape": health.live_wape,
                "backtest_wape": health.backtest_wape,
                "retrain": int(health.retrain),
                **{f"psi_{column}": value for column, value in health.psi.items()},
            }
        )
        mlflow.set_tag("reasons", "; ".join(health.reasons) or "none")
    return health


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--version", type=int, help="registered model version (default: the champion)")
    model_version = parser.parse_args().version

    mlflow.set_tracking_uri(get_settings().mlflow_tracking_uri)
    with connect() as conn:
        sales = read_frame(
            conn,
            "SELECT week, sku_id, region_id, segment, units, discount_pct,"
            " net_price_lc * eur_per_lc AS net_price_eur FROM v_sales_eur",
        )
        promos = read_frame(conn, "SELECT week, sku_id, region_id FROM promo_calendar")
        products = read_frame(conn, "SELECT sku_id, segment FROM dim_product")

    health = monitor(sales, promos, products, model_version)
    if health is None:
        print(f"Fewer than {MIN_WEEKS} new weeks since the model's training data; nothing to check yet.")
        return
    print(
        f"{health.weeks} new weeks: live WAPE {health.live_wape:.1%} vs backtest {health.backtest_wape:.1%}; "
        + ", ".join(f"PSI {c} {v:.3f}" for c, v in health.psi.items())
    )
    print("Retrain: " + ("; ".join(health.reasons) if health.retrain else "not needed"))


if __name__ == "__main__":
    main()
