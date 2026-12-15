import pytest

from marginpilot.guards.grounding import check_grounding, extract_numbers

RESULTS = [{"id": "Rabc12", "numbers": [-1234567.89, 0.035, 42.0, 18.25], "args": {"horizon_weeks": 12}}]


@pytest.mark.parametrize(
    ("text", "value", "tolerance"),
    [
        ("1.2M", 1.2e6, 0.05e6),
        ("EUR 3,450", 3450, 0.5),
        ("12.5%", 12.5, 0.05),
        ("-4.1", -4.1, 0.05),
        ("2.3 million", 2.3e6, 0.05e6),
        ("646.5k", 646.5e3, 50),  # lowercase units, as models often write them
        ("1.2m", 1.2e6, 0.05e6),
        ("2.5bn", 2.5e9, 0.05e9),
    ],
)
def test_extract_numbers(text, value, tolerance):
    [(_, found, tol)] = extract_numbers(text)
    assert found == pytest.approx(value)
    assert tol == pytest.approx(tolerance)


def test_words_starting_with_a_unit_letter_are_not_units():
    assert [value for _, value, _ in extract_numbers("over 12 months and 3 bins")] == [12.0, 3.0]


def test_dates_quarters_weeks_and_ids_are_not_numbers():
    assert extract_numbers("On 2025-07-01, in 2025Q3, Q3 2025, week 47 and 2025-11 [R3f9a1]") == []
    # Found in real runs: the days of dates written in words were rejected as figures.
    assert extract_numbers("27 July 2026, Sep 14, Nov. 16th and 2 Mar 2026") == []
    assert [value for _, value, _ in extract_numbers("March sales were 35 units, 27 Marketing leads")] == [
        35.0,
        27.0,
    ]


def test_grounded_answer_passes():
    answer = "Margin fell 1.23M EUR [Rabc12]; WAPE was 3.5%, 42 units over 12 weeks, about 18.3 per week."
    verdict = check_grounding(answer, RESULTS)
    assert verdict.ok, verdict


def test_unsupported_number_is_reported():
    verdict = check_grounding("Margin fell 999.5 EUR [Rabc12]", RESULTS)
    assert not verdict.ok
    assert verdict.unsupported == ["999.5"]


def test_unknown_citation_is_reported():
    verdict = check_grounding("42 units [Rfffff]", RESULTS)
    assert verdict.unknown_citations == ["Rfffff"]
    assert not verdict.ok


def test_numbers_from_the_question_years_and_small_counts_are_ignored():
    verdict = check_grounding(
        "A 7.5% rise in 2026 hits the top 3 SKUs.", RESULTS, question="What if prices rise 7.5%?"
    )
    assert verdict.ok
