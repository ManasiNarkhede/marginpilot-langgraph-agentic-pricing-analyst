"""Evaluation harness: case file, expected values, checks, a scripted end-to-end run and the report."""

from pathlib import Path

import pytest
from langchain_core.messages import AIMessage
from scripted import gt1_answer, route, scripted_graph

from marginpilot.evaluation.cases import Case, load_cases
from marginpilot.evaluation.expectations import expected_values
from marginpilot.evaluation.run import load_runs, run_case, run_suite
from marginpilot.evaluation.scoring import Run, render_report, score, summarize
from marginpilot.tools import ALL_TOOLS

CASES = Path(__file__).parents[1] / "eval" / "cases.yaml"


@pytest.fixture(scope="module")
def expected(dataset):
    return expected_values(dataset)


def test_case_file_is_valid(expected):
    cases = load_cases(CASES)
    tool_names = {t.name for t in ALL_TOOLS}
    assert len(cases) >= 45
    assert len({c.category for c in cases}) == 10
    for case in cases:
        assert {n.key for n in case.numbers} <= expected.keys(), case.id
        assert set(case.expected_mentions) <= expected.keys(), case.id
        assert set(case.tools + case.forbidden_tools) <= tool_names, case.id


def test_expected_values_match_the_planted_data(expected, dataset):
    gt = dataset.ground_truth
    assert expected["duplicate_rows"] == gt["GT4_data_quality"]["duplicate_rows"]
    assert expected["elasticity_budget"] == gt["elasticity_by_tier"]["budget"]
    assert expected["gt1_margin_change"] < 0
    assert expected["anomalies_2026"] >= len(gt["GT3_pricing_errors"])
    assert expected["passenger_skus"] == 80


def case(**fields) -> Case:
    return Case.model_validate({"id": "c", "category": "sql", "question": "q", **fields})


def test_checks_pass_on_a_good_run(expected):
    c = case(intent="analysis", tools=["run_sql"], numbers=["gt1_margin_change"], mentions=[["mix", "blend"]])
    change = abs(expected["gt1_margin_change"])
    run = Run(
        intent="analysis", tools_called=["run_sql"], answer=f"Margin fell {change / 1e6:.2f}M from mix."
    )
    result = score(c, run, expected)
    assert result.passed, result.checks


def test_checks_fail_with_reasons(expected):
    c = case(intent="analysis", tools=["margin_bridge"], forbidden_tools=["run_sql"], numbers=["units_2025"])
    run = Run(
        intent="forecast", tools_called=["run_sql"], tools_returned=["run_sql"], answer="About 12 units."
    )
    run.grounding = {"ok": False}
    result = score(c, run, expected)
    assert set(result.failed_checks) == {
        "intent",
        "tools",
        "forbidden_tools",
        "number:units_2025",
        "grounded",
    }


def test_whole_word_mentions(expected):
    c = case(mentions=[["NA", "North America"]], expected_mentions=["missing_week_region"])
    assert not score(c, Run(answer="Our analysis covers EU-W; ukraine is not a region."), expected).passed
    assert score(c, Run(answer="NA led revenue; the UK missed a week."), expected).passed


def test_refusal_and_pauses(expected):
    refused = score(case(refuse=True), Run(answer="The policies do not cover parental leave."), expected)
    assert refused.passed
    paused = case(clarify_answer="2024Q3 vs 2025Q3", approval=True)
    assert score(paused, Run(interrupts=["clarify", "approve_report"]), expected).passed
    assert score(paused, Run(), expected).failed_checks == ["clarified", "approval_requested"]


@pytest.mark.usefixtures("memory_warehouse")
def test_scripted_runs_cover_answers_clarifications_and_approvals(expected):
    graph, _ = scripted_graph(
        [
            route("analysis"),
            route("analysis", clarification="Which quarters?"),
            route("analysis"),
            route("report"),
        ],
        [*gt1_answer(), AIMessage("Need more detail? No."), *gt1_answer()],
    )
    plain = case(id="plain", category="margin", intent="analysis", tools=["margin_bridge"])
    clarified = case(id="clarified", category="clarification", clarify_answer="2024Q3 vs 2025Q3")
    report = case(id="report", category="report", intent="report", approval=True, tools=["margin_bridge"])

    results = [score(c, run_case(graph, c, "test"), expected) for c in (plain, clarified, report)]

    assert [r.passed for r in results] == [True, True, True], [r.failed_checks for r in results]
    assert results[2].run.answer.startswith("mix:")  # the draft is scored, not the "not published" message
    summary = summarize(results, price_per_mtok=1.0)
    assert summary["task_success"] == 1.0
    report_md = render_report(results, summary, {"Run": "test"})
    assert "| Task success (all checks pass) | 100% of 3 cases |" in report_md
    assert "## Failures" not in report_md


@pytest.mark.usefixtures("memory_warehouse")
@pytest.mark.parametrize(
    "provider_error", ["Error code: 429 - free-models-per-day", "Error code: 404 - Provider returned error"]
)
def test_suite_stops_when_the_provider_is_unavailable_and_resumes(expected, tmp_path, provider_error):
    def rate_limited(messages):
        raise RuntimeError(provider_error)

    cases = [case(id="a"), case(id="b")]
    path = tmp_path / "results.jsonl"
    first, _ = scripted_graph([route("analysis"), route("analysis")], [AIMessage("One."), rate_limited])

    runs, stopped = run_suite(first, cases, expected, path, "day-1", resume=False)
    assert stopped
    assert list(runs) == ["a"]
    assert list(load_runs(path)) == ["a"]  # the rate-limited case is not saved

    second, analyst = scripted_graph([route("analysis")], [AIMessage("Two.")])
    runs, stopped = run_suite(second, cases, expected, path, "day-2", resume=True)
    assert not stopped
    assert len(analyst.seen) == 1  # only the remaining case ran
    assert {case_id: run.answer for case_id, run in load_runs(path).items()} == {"a": "One.", "b": "Two."}

    # A requested re-run goes before a new case listed earlier, and max_cases caps the run.
    third, analyst = scripted_graph([route("analysis")], [AIMessage("Two, again.")])
    with_new = [case(id="c"), *cases]
    run_suite(third, with_new, expected, path, "day-3", resume=True, rerun={"b"}, max_cases=1)
    assert len(analyst.seen) == 1
    assert {case_id: run.answer for case_id, run in load_runs(path).items()} == {
        "a": "One.",
        "b": "Two, again.",
    }
