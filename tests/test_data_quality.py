import pandas as pd
import pytest

from marginpilot.analytics.data_quality import run_checks


@pytest.fixture(scope="module")
def results(dataset):
    tables = {
        name: getattr(dataset, name) for name in ("fact_sales", "fx_rates", "dim_product", "dim_region")
    }
    return {r.id: r for r in run_checks(tables)}


def test_gt4_defects_are_reported(results, dataset):
    gt = dataset.ground_truth["GT4_data_quality"]
    assert results["unique_key"].failed_count == gt["duplicate_rows"]
    assert results["cost_present"].failed_count == gt["null_cost_rows"]
    assert results["fx_fresh"].failed_count == len(dataset.dim_region.currency.unique())

    missing = results["weeks_complete"]
    assert missing.failed_count == 1
    assert missing.sample[0]["region_id"] == gt["missing_region"]
    assert missing.sample[0]["week"] == pd.Timestamp(gt["missing_week"])


def test_planted_deep_discounts_break_the_range_rule(results, dataset):
    deep = [e for e in dataset.ground_truth["GT3_pricing_errors"] if e["kind"] == "deep_discount"]
    assert results["discount_range"].failed_count == len(deep)


@pytest.mark.parametrize("rule_id", ["price_positive", "known_keys"])
def test_clean_rules_pass(results, rule_id):
    assert results[rule_id].passed
    assert results[rule_id].sample == []


def test_rule_selection(dataset):
    tables = {
        name: getattr(dataset, name) for name in ("fact_sales", "fx_rates", "dim_product", "dim_region")
    }
    assert [r.id for r in run_checks(tables, ["fx_fresh"])] == ["fx_fresh"]
