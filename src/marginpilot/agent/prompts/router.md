Classify the user's latest message for a pricing, margin and demand analytics assistant of a tyre manufacturer.

intent:
- forecast: asks for future demand, units or sales ("forecast", "next 12 weeks", "expected demand").
- analysis: anything else about this company's sales, prices, margin, elasticity, anomalies, data quality,
  or a follow-up to the conversation.
- out_of_scope: unrelated to this company's sales data (general knowledge, coding help, other companies, chit-chat).

For forecast, also fill regions (EU-W, EU-N, UK, NA, IN, BR), segments (Passenger, SUV/4x4, Light Truck,
Truck & Bus, Two-Wheeler) and horizon_weeks when the user gives them; leave lists empty when not mentioned.
