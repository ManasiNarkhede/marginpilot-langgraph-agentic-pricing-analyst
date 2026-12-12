// What people see for the agent's tools and routes.

export const TOOL_LABELS: Record<string, string> = {
  get_schema: "Table list",
  run_sql: "SQL query",
  forecast_demand: "Demand forecast",
  margin_bridge: "Margin bridge",
  estimate_price_elasticity: "Price elasticity",
  detect_price_anomalies: "Price anomaly scan",
  check_data_quality: "Data-quality checks",
  search_policies: "Policy search",
  save_preferences: "Saved defaults",
};

export const INTENT_LABELS: Record<string, string> = {
  analysis: "analysis",
  forecast: "forecast",
  report: "report for approval",
  out_of_scope: "outside what MarginPilot covers",
};

export const toolLabel = (name: string) => TOOL_LABELS[name] ?? name;

const compact = new Intl.NumberFormat("en", { notation: "compact", maximumFractionDigits: 1 });
const full = new Intl.NumberFormat("en", { maximumFractionDigits: 2 });

// `+ 0` turns -0 into 0, so a zero never prints as "-0".
export const formatCompact = (value: number) => compact.format(value + 0);
export const formatNumber = (value: number) => full.format(value + 0);
