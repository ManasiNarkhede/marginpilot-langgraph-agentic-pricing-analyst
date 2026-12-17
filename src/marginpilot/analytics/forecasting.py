"""Weekly demand forecasting: statistical models, a global LightGBM and their average (Ensemble),
rolling-origin backtests and a champion model per series that must beat the seasonal-naive baseline.

Series are weekly units per (region, segment). The planned promotion share from the promo calendar is known in
advance, so LightGBM uses it as a future input.
"""

import math
import re
from dataclasses import dataclass

import lightgbm as lgb
import numpy as np
import pandas as pd
from mlforecast import MLForecast
from mlforecast.lag_transforms import RollingMean
from mlforecast.target_transforms import Differences, GlobalSklearnTransformer, LocalStandardScaler
from sklearn.preprocessing import FunctionTransformer
from statsforecast import StatsForecast
from statsforecast.models import MSTL, AutoTheta, SeasonalNaive
from utilsforecast.preprocessing import fill_gaps

FREQ = "W-MON"
SEASON = 52
BASELINE = "SeasonalNaive"
LIGHTGBM = "LightGBM"
ENSEMBLE = "Ensemble"
ENSEMBLE_OF = (LIGHTGBM, "MSTL")
LEVEL = ("region_id", "segment")
IDS = ["unique_id", "ds"]
INTERVAL_LEVEL = 0.8


@dataclass(frozen=True)
class Backtest:
    predictions: pd.DataFrame  # unique_id, ds, cutoff, y, one column per model
    metrics: pd.DataFrame  # unique_id, model, wape, mape, bias
    champions: pd.DataFrame  # unique_id, champion, wape, baseline_wape, fallback, interval


@dataclass(frozen=True)
class Forecast:
    values: pd.DataFrame  # unique_id, ds, model, yhat, lo, hi (80% range)
    drivers: pd.Series  # mean |SHAP contribution| per LightGBM feature, largest first


def weekly_series(sales: pd.DataFrame, level: tuple[str, ...] = LEVEL) -> pd.DataFrame:
    """Weekly units per series from v_sales_eur rows. Missing weeks are filled by interpolation."""
    df = sales.assign(week=pd.to_datetime(sales.week)).groupby([*level, "week"], as_index=False).units.sum()
    df = pd.DataFrame(
        {
            "unique_id": df[list(level)].astype(str).agg("|".join, axis=1),
            "ds": df.week,
            "y": df.units.astype(float),
        }
    )
    df = fill_gaps(df, freq=FREQ)
    df["y"] = df.groupby("unique_id").y.transform(lambda s: s.interpolate(limit_direction="both"))
    return df.sort_values(IDS).reset_index(drop=True)


def promo_share(
    promo_calendar: pd.DataFrame,
    sales: pd.DataFrame,
    dim_product: pd.DataFrame,
    level: tuple[str, ...] = LEVEL,
) -> pd.DataFrame:
    """Share of a series' SKU x region items on planned promotion each week, history and future."""
    assortment = sales[["sku_id", "region_id"]].drop_duplicates().merge(dim_product, on="sku_id")
    items = assortment.groupby(list(level)).size().rename("items")
    promos = (
        promo_calendar.merge(assortment[["sku_id", "region_id"]], on=["sku_id", "region_id"])
        .merge(dim_product, on="sku_id")
        .assign(week=lambda d: pd.to_datetime(d.week))
        .groupby([*level, "week"])
        .size()
        .rename("promos")
        .reset_index()
        .join(items, on=list(level))
    )
    return pd.DataFrame(
        {
            "unique_id": promos[list(level)].astype(str).agg("|".join, axis=1),
            "ds": promos.week,
            "promo_share": promos.promos / promos["items"],
        }
    )


def backtest(
    series: pd.DataFrame,
    exog: pd.DataFrame | None = None,
    h: int = 12,
    n_windows: int = 4,
    step_size: int | None = None,
) -> Backtest:
    """Rolling-origin backtest; windows start step_size weeks apart (default h, back to back)."""
    step = step_size or h
    stat = _stat_models().cross_validation(
        df=series[["unique_id", "ds", "y"]], h=h, n_windows=n_windows, step_size=step
    )
    ml = _ml_model().cross_validation(
        df=_with_exog(series, exog), n_windows=n_windows, h=h, step_size=step, static_features=[]
    )
    predictions = _add_ensemble(stat.merge(ml.drop(columns="y"), on=[*IDS, "cutoff"]))
    metrics = score(predictions, by=("unique_id", "model"))
    champions = pick_champions(metrics)
    return Backtest(
        predictions, metrics, champions.join(interval_widths(predictions, champions), on="unique_id")
    )


def score(predictions: pd.DataFrame, by: tuple[str, ...] = ("unique_id", "model")) -> pd.DataFrame:
    """WAPE, MAPE and bias (+ = over-forecast) from backtest predictions."""
    long = predictions.melt(id_vars=[*IDS, "cutoff", "y"], var_name="model", value_name="yhat")
    err = long.yhat - long.y
    long = long.assign(abs_err=err.abs(), err=err, ape=(err / long.y).abs().where(long.y != 0))
    g = long.groupby(list(by))
    return pd.DataFrame(
        {"wape": g.abs_err.sum() / g.y.sum(), "mape": g.ape.mean(), "bias": g.err.sum() / g.y.sum()}
    ).reset_index()


def pick_champions(metrics: pd.DataFrame) -> pd.DataFrame:
    """Lowest-WAPE model per series. fallback=True when no model beats the seasonal-naive baseline."""
    best = metrics.loc[metrics.groupby("unique_id").wape.idxmin(), ["unique_id", "model", "wape"]]
    baseline = metrics[metrics.model == BASELINE].set_index("unique_id").wape.rename("baseline_wape")
    champions = best.rename(columns={"model": "champion"}).join(baseline, on="unique_id")
    champions["fallback"] = champions.champion == BASELINE
    return champions.reset_index(drop=True)


def interval_widths(
    predictions: pd.DataFrame, champions: pd.DataFrame, level: float = INTERVAL_LEVEL
) -> pd.Series:
    """Relative half-width of each series' forecast range from |actual - forecast| / forecast over the
    champion's backtest weeks (split conformal): the k-th smallest of n errors, k = ceil((n + 1) * level).
    Backtest errors do not grow across the horizon, so one width per series is used."""
    long = predictions.melt(id_vars=[*IDS, "cutoff", "y"], var_name="champion", value_name="yhat").merge(
        champions[["unique_id", "champion"]], on=["unique_id", "champion"]
    )
    rel = ((long.y - long.yhat).abs() / long.yhat).where(long.yhat > 0).dropna()
    return rel.groupby(long.unique_id).agg(lambda r: _conformal(r.to_numpy(), level)).rename("interval")


def _conformal(errors: np.ndarray, level: float) -> float:
    k = math.ceil((len(errors) + 1) * level)
    return float(np.sort(errors)[min(k, len(errors)) - 1])


def fit_lightgbm(series: pd.DataFrame, exog: pd.DataFrame | None = None) -> MLForecast:
    return _ml_model().fit(_with_exog(series, exog), static_features=[])


def forecast(
    series: pd.DataFrame, champions: pd.DataFrame, exog: pd.DataFrame | None = None, h: int = 12
) -> Forecast:
    """Forecast h weeks with every model and keep each series' champion, with its 80% range (lo, hi)."""
    stat = _stat_models().forecast(df=series[["unique_id", "ds", "y"]], h=h)
    mlf = fit_lightgbm(series, exog)
    ml = mlf.predict(h=h, X_df=future_exog(series, exog, h) if exog is not None else None)
    long = _add_ensemble(stat.merge(ml, on=IDS)).melt(id_vars=IDS, var_name="model", value_name="yhat")
    chosen = long.merge(
        champions.rename(columns={"champion": "model"})[["unique_id", "model", "interval"]],
        on=["unique_id", "model"],
    )
    yhat = chosen.yhat.clip(lower=0)
    values = chosen[[*IDS, "model"]].assign(
        yhat=yhat, lo=yhat * (1 - chosen.interval).clip(lower=0), hi=yhat * (1 + chosen.interval)
    )
    return Forecast(values.sort_values(IDS).reset_index(drop=True), lightgbm_drivers(mlf, series, exog))


def future_exog(series: pd.DataFrame, exog: pd.DataFrame, h: int) -> pd.DataFrame:
    last = series.groupby("unique_id").ds.max()
    steps = pd.to_timedelta(np.arange(1, h + 1) * 7, unit="D")
    future = pd.DataFrame([(uid, ds + step) for uid, ds in last.items() for step in steps], columns=IDS)
    return future.merge(exog, on=IDS, how="left").fillna({"promo_share": 0.0})


def lightgbm_drivers(mlf: MLForecast, series: pd.DataFrame, exog: pd.DataFrame | None = None) -> pd.Series:
    """Mean absolute SHAP contribution per feature (LightGBM's built-in TreeSHAP)."""
    features = mlf.preprocess(_with_exog(series, exog), static_features=[])[mlf.ts.features_order_]
    contrib = mlf.models_[LIGHTGBM].predict(features, pred_contrib=True)[:, :-1]  # last column is the bias
    return pd.Series(np.abs(contrib).mean(axis=0), index=features.columns).sort_values(ascending=False)


def describe_feature(name: str) -> str:
    """Plain words for a LightGBM feature name. Lags are taken of the change vs the same week a year before,
    e.g. lag1 -> change vs last year, 1 week earlier."""
    if lag := re.fullmatch(r"lag(\d+)", name):
        return f"change vs last year, {_weeks(lag[1])} earlier"
    if rolling := re.fullmatch(r"rolling_mean_lag(\d+)_window_size(\d+)", name):
        return f"average change vs last year over {_weeks(rolling[2])}, ending {_weeks(rolling[1])} earlier"
    return {"_week_of_year": "week of the year", "promo_share": "share of units on planned promotion"}.get(
        name, ""
    )


def _add_ensemble(predictions: pd.DataFrame) -> pd.DataFrame:
    """Equal-weight average of LightGBM and MSTL: their errors differ, so the average is usually steadier."""
    return predictions.assign(**{ENSEMBLE: predictions[list(ENSEMBLE_OF)].mean(axis=1)})


def _weeks(n: str) -> str:
    return f"{n} week" if n == "1" else f"{n} weeks"


def _with_exog(series: pd.DataFrame, exog: pd.DataFrame | None) -> pd.DataFrame:
    if exog is None:
        return series
    return series.merge(exog, on=IDS, how="left").fillna({"promo_share": 0.0})


def _stat_models() -> StatsForecast:
    return StatsForecast(
        models=[
            SeasonalNaive(season_length=SEASON),
            MSTL(season_length=SEASON),
            AutoTheta(season_length=SEASON),
        ],
        freq=FREQ,
        n_jobs=1,
    )


def _week_of_year(dates: pd.DatetimeIndex) -> np.ndarray:
    return dates.isocalendar().week.to_numpy(dtype=int)


def _ml_model() -> MLForecast:
    """LightGBM learns the scaled change in log units vs the same week last year, so growth and price steps
    carry into the forecast instead of being capped at the training range. L1 loss matches WAPE."""
    model = lgb.LGBMRegressor(
        objective="l1", n_estimators=300, learning_rate=0.05, num_leaves=15, random_state=0, verbosity=-1
    )
    return MLForecast(
        models={LIGHTGBM: model},
        freq=FREQ,
        lags=[1, 2, SEASON],
        lag_transforms={1: [RollingMean(window_size=4)]},
        date_features=[_week_of_year],
        target_transforms=[
            GlobalSklearnTransformer(FunctionTransformer(np.log1p, np.expm1)),
            Differences([SEASON]),
            LocalStandardScaler(),
        ],
    )
