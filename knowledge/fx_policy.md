# FX policy

## Reporting currency
All management reporting is in EUR. Local currencies are EUR (EU-West), SEK (EU-North), GBP (United
Kingdom), USD (North America), INR (India) and BRL (Brazil).

## Rates
Treasury loads one rate per currency per week, expressed as EUR per unit of local currency. When a weekly
rate is missing, reports use the latest available rate (carried forward) and the data-quality check flags
the stale rate.

## FX effect
The FX effect in a margin bridge is the change in EUR revenue caused only by the change in exchange rates,
measured at current-period prices and volumes. Local prices are not changed automatically when a currency
moves; repricing for currency moves is a regional decision.
