"""Data-quality rules over the raw tables. Each rule returns the offending rows."""

from collections.abc import Callable, Mapping
from dataclasses import dataclass

import pandas as pd

Tables = Mapping[str, pd.DataFrame]  # fact_sales, fx_rates, dim_product, dim_region
KEY = ["week", "sku_id", "region_id"]
MAX_DISCOUNT = 0.6
MAX_FX_LAG = pd.Timedelta(weeks=1)
SAMPLE_ROWS = 5


@dataclass(frozen=True)
class Rule:
    id: str
    description: str
    find: Callable[[Tables], pd.DataFrame]


@dataclass(frozen=True)
class RuleResult:
    id: str
    description: str
    failed_count: int
    sample: list[dict]

    @property
    def passed(self) -> bool:
        return self.failed_count == 0


def _duplicate_keys(t: Tables) -> pd.DataFrame:
    sales = t["fact_sales"]
    return sales[sales.duplicated(KEY, keep="first")]


def _missing_cost(t: Tables) -> pd.DataFrame:
    sales = t["fact_sales"]
    return sales[sales.unit_cost_eur.isna()]


def _discount_out_of_range(t: Tables) -> pd.DataFrame:
    sales = t["fact_sales"]
    return sales[(sales.discount_pct < 0) | (sales.discount_pct > MAX_DISCOUNT)]


def _non_positive_price(t: Tables) -> pd.DataFrame:
    sales = t["fact_sales"]
    return sales[(sales.net_price_lc <= 0) | (sales.list_price_lc <= 0)]


def _missing_weeks(t: Tables) -> pd.DataFrame:
    present = t["fact_sales"][["region_id", "week"]].drop_duplicates()
    span = present.groupby("region_id").week.agg(["min", "max"])
    expected = pd.concat(
        [
            pd.DataFrame({"region_id": r, "week": pd.date_range(s["min"], s["max"], freq="7D")})
            for r, s in span.iterrows()
        ]
    )
    merged = expected.merge(present, how="left", indicator=True)
    return merged.loc[merged._merge == "left_only", ["region_id", "week"]].reset_index(drop=True)


def _stale_fx(t: Tables) -> pd.DataFrame:
    latest_sales = t["fact_sales"].week.max()
    latest_fx = t["fx_rates"].groupby("currency", as_index=False).week.max()
    return latest_fx[latest_fx.week < latest_sales - MAX_FX_LAG]


def _unknown_keys(t: Tables) -> pd.DataFrame:
    sales = t["fact_sales"]
    known = sales.sku_id.isin(t["dim_product"].sku_id) & sales.region_id.isin(t["dim_region"].region_id)
    return sales[~known]


RULES = (
    Rule("unique_key", "One row per week, SKU and region", _duplicate_keys),
    Rule("cost_present", "Unit cost is filled in", _missing_cost),
    Rule("discount_range", f"Discount between 0% and {MAX_DISCOUNT:.0%}", _discount_out_of_range),
    Rule("price_positive", "List and net prices are positive", _non_positive_price),
    Rule("weeks_complete", "Every region has data for every week", _missing_weeks),
    Rule("fx_fresh", "FX rates are at most one week behind sales", _stale_fx),
    Rule("known_keys", "SKU and region exist in the dimension tables", _unknown_keys),
)


def run_checks(tables: Tables, rule_ids: list[str] | None = None) -> list[RuleResult]:
    rules = [r for r in RULES if rule_ids is None or r.id in rule_ids]
    results = []
    for rule in rules:
        failed = rule.find(tables)
        sample = failed.head(SAMPLE_ROWS).astype(object).where(failed.head(SAMPLE_ROWS).notna(), None)
        results.append(RuleResult(rule.id, rule.description, len(failed), sample.to_dict("records")))
    return results
