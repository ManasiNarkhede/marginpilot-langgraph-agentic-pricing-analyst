# Limitations, risks and usage

MarginPilot is built to be checked: numbers are traced, roles are enforced outside the model, and reports
wait for a person. It still has limits worth knowing before trusting an answer.

## Limitations

- **Synthetic data.** Four years of generated weekly sales with planted scenarios. Accuracy figures (forecast
  WAPE, elasticity recovery) describe this data; real sales are noisier.
- **Number checks, not claim checks.** The validator confirms each number appears in a tool result. A correct
  number attached to the wrong label passes; a number the model derives from two tool values fails by design.
- **Elasticity.** OLS assumes prices are set independently of demand. In the synthetic data they are; with real
  prices that respond to demand, estimates can be biased and need experiments or instruments.
- **Forecasts.** One level (region × segment) and a small backtest: 2 windows in the agent (the latest weeks and
  the forecast weeks one year earlier), 4 in the training pipeline. The 80% weekly ranges come from the
  champion's backtest errors (split conformal). In checks at four past cutoffs, 12-week ranges held 79% of
  actual weeks on average, but only 72% at one cutoff: a season can still be harder than the same weeks last
  year. The range is per week; adding weekly bounds does not give a range for the total. Monitoring thresholds
  (live WAPE above 1.25x backtest, PSI above 0.2) are common rules of thumb, not tuned on real data.
- **Materialized views.** `v_sales_eur` and `v_sales_summary` reflect the last data load; loading new data
  must rebuild them (the loader does).
- **Knowledge base.** 31 short passages; the 0.6 similarity floor was calibrated on a handful of questions.
- **Authentication.** Static API keys from the environment, no SSO, expiry or rotation. `LOCAL_SIGN_IN=true`
  lets the web app sign in as any configured user without a key; it is meant only for running on your own
  machine and must stay off anywhere others can reach the app.
- **Scale.** Single connections for the checkpointer and store, one API process. Fine for a team demo, not for
  many concurrent users.
- **Model behaviour.** Routing, tool choice and wording depend on the models configured and vary between runs.
  The evaluation suite measures this; it does not guarantee it.

## Risks and mitigations

| Risk | Mitigation |
|---|---|
| Invented or miscalculated numbers | Tools compute; validator retries up to twice, then flags untraced figures in the answer |
| Destructive or expensive SQL | Read-only database role with a 5 s limit; single-SELECT guard, table allow-list per role, row limit |
| Cost data reaching viewers | Viewer tools and tables exclude cost; every tool re-checks the role |
| Prompt injection (user or document) | Passages are labelled as reference text; roles and approvals are enforced in code, not by the model |
| Unapproved reports going out | Reports pause for approval; only an approver key can publish |
| Runaway loops or spend | 12 tool calls and 40k tokens per question, recursion limit 40, cheap router model |
| Model provider outage | Retries, then a fallback model from another provider |
| Leaked conversations | Threads are private to their owner; approvers may open them to review reports |

## Usage guidelines

- **Ask about** margin changes between periods, price sensitivity and price what-ifs, demand forecasts,
  suspicious prices, data completeness and freshness, and pricing or reporting policy.
- **Read the badge.** "Every number traced to a tool result" means each figure matches a tool output. A red
  "Not traced" note lists figures to verify before using them.
- **Open the sources.** Click a result id to see the table or chart behind a number.
- **Check data quality first** when a result looks surprising; duplicate loads, missing costs or stale FX
  rates change totals.
- **"Not covered" is an answer.** When the policies do not cover a question, MarginPilot says so instead of
  guessing; ask the policy owner.
- **Reports are drafts until approved.** Share the conversation id with an approver; they can publish, request
  changes or reject.
