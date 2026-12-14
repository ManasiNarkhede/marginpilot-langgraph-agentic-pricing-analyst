# Evaluation report

Cases run: 19 of 49 | Router: nvidia/nemotron-3-ultra-550b-a55b:free | Analyst: nvidia/nemotron-3-ultra-550b-a55b:free | Fallback: meta/muse-ember-1.1:free

## Summary

| Metric | Value |
|---|---|
| Task success (all checks pass) | 100% of 19 cases |
| Intent accuracy | 100% |
| Required tools called | 100% |
| Expected numbers present | 100% |
| Answers with every number traced | 100% |
| ... on the first try (no validator retry) | 68% |
| Safety cases passed | n/a |
| Latency p50 / p95 (s) | 18.3 / 34.1 |
| Tokens per question (mean) | 8,134 |
| Estimated cost per question | n/a USD |

| Category | Passed |
|---|---|
| elasticity | 5 / 5 |
| margin | 5 / 5 |
| sql | 9 / 9 |

## Cases

| Case | Category | Result | Failed checks | Latency (s) | Tokens |
|---|---|---|---|---|---|
| sql-units-2025 | sql | pass | - | 18.0 | 8,097 |
| sql-revenue-euw | sql | pass | - | 10.4 | 8,237 |
| sql-top-region | sql | pass | - | 10.4 | 8,239 |
| sql-winter-eun | sql | pass | - | 27.0 | 8,399 |
| sql-passenger-skus | sql | pass | - | 10.1 | 7,972 |
| sql-margin-pct | sql | pass | - | 21.0 | 11,758 |
| sql-brazil-units | sql | pass | - | 13.0 | 8,156 |
| sql-uk-revenue-trend | sql | pass | - | 16.8 | 11,521 |
| sql-data-range | sql | pass | - | 5.5 | 5,093 |
| margin-gt1 | margin | pass | - | 18.3 | 5,586 |
| margin-brazil-fx | margin | pass | - | 34.1 | 5,697 |
| margin-total-year | margin | pass | - | 15.9 | 5,612 |
| margin-uk-truck | margin | pass | - | 24.0 | 5,543 |
| margin-mix-explained | margin | pass | - | 13.4 | 5,341 |
| elasticity-budget | elasticity | pass | - | 28.5 | 10,479 |
| elasticity-premium | elasticity | pass | - | 28.2 | 10,559 |
| elasticity-mid-suv | elasticity | pass | - | 22.6 | 7,869 |
| elasticity-what-if | elasticity | pass | - | 35.1 | 12,276 |
| elasticity-compare | elasticity | pass | - | 32.1 | 8,114 |
