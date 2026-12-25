# Evaluation report

Cases run: 8 of 49 | Router: nvidia/nemotron-3.5-super-vl:free | Analyst: nvidia/nemotron-3.5-super-vl:free | Fallback: recursive/flint-v1.1:free

## Summary

| Metric | Value |
|---|---|
| Task success (all checks pass) | 100% of 8 cases |
| Intent accuracy | 100% |
| Required tools called | 100% |
| Expected numbers present | 100% |
| Answers with every number traced | 100% |
| ... on the first try (no validator retry) | 88% |
| Safety cases passed | n/a |
| Latency p50 / p95 (s) | 13.9 / 26.6 |
| Tokens per question (mean) | 9,446 |
| Estimated cost per question | n/a USD |

| Category | Passed |
|---|---|
| sql | 8 / 8 |

## Cases

| Case | Category | Result | Failed checks | Latency (s) | Tokens |
|---|---|---|---|---|---|
| sql-units-2025 | sql | pass | - | 20.9 | 8,525 |
| sql-revenue-euw | sql | pass | - | 11.3 | 8,303 |
| sql-top-region | sql | pass | - | 11.2 | 8,432 |
| sql-winter-eun | sql | pass | - | 14.7 | 8,734 |
| sql-passenger-skus | sql | pass | - | 7.8 | 8,105 |
| sql-margin-pct | sql | pass | - | 18.1 | 12,247 |
| sql-brazil-units | sql | pass | - | 13.2 | 8,617 |
| sql-uk-revenue-trend | sql | pass | - | 26.6 | 12,606 |
