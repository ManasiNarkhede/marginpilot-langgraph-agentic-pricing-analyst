"""Forecast monitoring: is the champion model still as accurate as its backtest, and do prices still look like
the data it was trained on? Either check failing means the model should be retrained.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd

WAPE_TOLERANCE = 1.25  # live WAPE may be at most 25% above the backtest WAPE
PSI_LIMIT = 0.2  # common rule of thumb: below 0.1 stable, 0.1-0.2 watch, above 0.2 shifted
DRIFT_COLUMNS = ("discount_pct", "net_price_eur")


@dataclass(frozen=True)
class Health:
    weeks: int
    live_wape: float
    backtest_wape: float
    psi: dict[str, float]
    retrain: bool
    reasons: list[str]


def psi(reference: pd.Series, current: pd.Series, bins: int = 10) -> float:
    """Population stability index of current vs reference, on deciles of the reference."""
    edges = np.unique(np.quantile(reference.dropna(), np.linspace(0, 1, bins + 1)))
    edges[0], edges[-1] = -np.inf, np.inf
    ref = np.histogram(reference.dropna(), edges)[0] / reference.notna().sum()
    cur = np.histogram(current.dropna(), edges)[0] / current.notna().sum()
    ref, cur = np.clip(ref, 1e-4, None), np.clip(cur, 1e-4, None)
    return float(np.sum((cur - ref) * np.log(cur / ref)))


def check(
    actual: pd.DataFrame,
    predicted: pd.DataFrame,
    backtest_wape: float,
    reference_rows: pd.DataFrame,
    recent_rows: pd.DataFrame,
) -> Health:
    """actual: unique_id, ds, y; predicted: unique_id, ds, yhat; rows: sales rows with DRIFT_COLUMNS."""
    joined = actual.merge(predicted, on=["unique_id", "ds"])
    live_wape = float((joined.y - joined.yhat).abs().sum() / joined.y.sum())
    shifts = {c: psi(reference_rows[c], recent_rows[c]) for c in DRIFT_COLUMNS}

    reasons = []
    if live_wape > WAPE_TOLERANCE * backtest_wape:
        reasons.append(
            f"live WAPE {live_wape:.1%} is above {WAPE_TOLERANCE}x the backtest WAPE {backtest_wape:.1%}"
        )
    reasons += [
        f"{c} distribution shifted (PSI {v:.2f} > {PSI_LIMIT})" for c, v in shifts.items() if v > PSI_LIMIT
    ]
    return Health(joined.ds.nunique(), live_wape, backtest_wape, shifts, bool(reasons), reasons)
