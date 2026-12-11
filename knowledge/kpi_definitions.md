# KPI definitions

## Revenue and margin
Net price is list price minus discount, in local currency. Net revenue in EUR is units times net price times
the EUR rate of the local currency for that week. Margin in EUR is net revenue in EUR minus units times
unit cost in EUR. Margin percent is margin divided by net revenue.

## Margin bridge
A margin bridge explains the change in margin between two periods. Volume effect: change in total units
times the base period's average unit margin. Mix effect: the shift of units between products with different
unit margins. Price effect: change in net price at base FX rates. FX effect: change in EUR rates at current
prices. Cost effect: change in unit cost. New and discontinued items are shown separately. The effects add
up exactly to the margin change.

## Forecast accuracy
WAPE is the sum of absolute forecast errors divided by the sum of actual units. Bias is the sum of
(forecast minus actual) divided by the sum of actual units; positive bias means over-forecasting. MAPE is the
average absolute percentage error over weeks with non-zero actuals. WAPE is the primary accuracy KPI.

## Price elasticity
Own-price elasticity is the percentage change in units for a 1% change in net price, estimated with a
log-log regression that controls for product, region, season and promotions.
