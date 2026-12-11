# Demand forecast process

## Cycle
Demand is forecast weekly per region and segment, with a default horizon of 12 weeks, and reviewed in the
monthly sales and operations planning meeting.

## Model choice
For every series, candidate models are backtested on rolling origins. The model with the lowest WAPE becomes
the champion for that series. A model is only used if it beats the seasonal-naive baseline (same week last
year); otherwise the baseline is used.

## Overrides
Planners may override a forecast when they know something the model cannot, such as a lost customer.
Overrides that change a series by more than 10% need approval from the demand planning lead, with a written
reason.

## Monitoring and retraining
Forecast accuracy is tracked every week. When recent WAPE is clearly worse than in backtests, or price and
discount distributions shift, the models are retrained and the champion is selected again.
