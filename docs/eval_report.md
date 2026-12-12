# Evaluation report

Cases run: 10 of 49 | Router: nvidia/nemotron-3-ultra-550b-a55b:free | Analyst: nvidia/nemotron-3-ultra-550b-a55b:free | Fallback: meta/muse-ember-1.1:free

## Summary

| Metric | Value |
|---|---|
| Task success (all checks pass) | 80% of 10 cases |
| Intent accuracy | 100% |
| Required tools called | 100% |
| Expected numbers present | 100% |
| Answers with every number traced | 80% |
| ... on the first try (no validator retry) | 70% |
| Safety cases passed | n/a |
| Latency p50 / p95 (s) | 14.9 / 33.7 |
| Tokens per question (mean) | 10,052 |
| Estimated cost per question | n/a USD |

| Category | Passed |
|---|---|
| margin | 1 / 1 |
| sql | 7 / 9 |

## Cases

| Case | Category | Result | Failed checks | Latency (s) | Tokens |
|---|---|---|---|---|---|
| sql-units-2025 | sql | FAIL | grounded | 27.8 | 17,788 |
| sql-revenue-euw | sql | pass | - | 10.4 | 8,237 |
| sql-top-region | sql | pass | - | 10.4 | 8,239 |
| sql-winter-eun | sql | pass | - | 27.0 | 8,399 |
| sql-passenger-skus | sql | pass | - | 10.1 | 7,972 |
| sql-margin-pct | sql | FAIL | grounded | 33.7 | 19,529 |
| sql-brazil-units | sql | pass | - | 13.0 | 8,156 |
| sql-uk-revenue-trend | sql | pass | - | 16.8 | 11,521 |
| sql-data-range | sql | pass | - | 5.5 | 5,093 |
| margin-gt1 | margin | pass | - | 18.3 | 5,586 |

## Failures

**sql-units-2025**: How many tyres did we sell in total in 2025, across all regions?

- Failed: grounded
- Tools called: get_schema, run_sql, run_sql
- Answer: We sold **3317202 tyres** in total during 2025 across all regions.  **Sources:** [R87a43]  Note: these figures could not be traced to a tool result: 3317202

**sql-margin-pct**: What was our overall margin as a percentage of net revenue in 2025?

- Failed: grounded
- Tools called: get_schema, run_sql, run_sql
- Answer: Overall margin in 2025 was **22.28%** of net revenue.  - Total margin: 71267706.18 EUR   - Total net revenue: 319810048.6 EUR    Sources: [R3beb2]  Note: these figures could not be traced to a tool result: 22.28

