# Data-quality standards

## Load schedule
Weekly sales are loaded by Tuesday 06:00 UTC for the previous week. FX rates are loaded by Monday 18:00 UTC.
Sales data is owned by the sales operations team; FX rates by treasury.

## Rules
There is one sales row per week, SKU and region; when a week is loaded twice, the latest load is used.
Rows without a unit cost are held back from margin reporting until the cost is filled in. Discounts must be
between 0% and 60%. Prices must be positive. Every region must have data for every week. FX rates may be at
most one week behind sales.

## Escalation
Failed rules are reported to the data owner the same day. Pricing errors (for example a price keyed ten
times too high) are corrected at the source system, never in reports.
