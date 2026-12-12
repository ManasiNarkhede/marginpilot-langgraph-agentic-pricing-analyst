import { formatNumber, toolLabel } from "../labels";
import type { Row, ToolResult } from "../types";
import { BarChart } from "./BarChart";

/** Result sections that read better as a chart, keyed by "tool/section". */
const CHARTS: Record<string, { title: string; label: string; value: string; exclude?: string[] }> = {
  "margin_bridge/bridge": {
    title: "Margin change by effect, EUR",
    label: "item",
    value: "eur",
    exclude: ["margin_base", "margin_current"],
  },
  "forecast_demand/forecast summary": {
    title: "Forecast vs the same weeks last year, %",
    label: "series",
    value: "change_vs_last_year_pct",
  },
};

export function Sources({ result }: { result: ToolResult }) {
  return (
    <section className="sources" aria-label={`Source ${result.id}`}>
      <p className="sources-title">
        <code>{result.id}</code> {toolLabel(result.tool)}
      </p>
      {Object.entries(result.rows).map(([section, rows]) => {
        const chart = CHARTS[`${result.tool}/${section}`];
        const chartRows = chart ? rows.filter((r) => !chart.exclude?.includes(String(r[chart.label]))) : [];
        return (
          <div key={section} className="sources-section">
            {chart && chartRows.length > 1 && <BarChart {...chart} rows={chartRows} />}
            <DataTable title={section} rows={rows} />
          </div>
        );
      })}
    </section>
  );
}

function DataTable({ title, rows }: { title: string; rows: Row[] }) {
  if (!rows.length) return null;
  const columns = Object.keys(rows[0]);
  return (
    <div className="table-wrap">
      <table>
        <caption>{title}</caption>
        <thead>
          <tr>
            {columns.map((c) => (
              <th key={c} scope="col">
                {c.replaceAll("_", " ")}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {rows.map((row, i) => (
            <tr key={i}>
              {columns.map((c) => (
                <td key={c} className={typeof row[c] === "number" ? "num" : undefined}>
                  {cell(row[c])}
                </td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

function cell(value: Row[string]): string {
  if (value === null) return "";
  if (typeof value === "number") return formatNumber(value);
  if (typeof value === "boolean") return value ? "yes" : "no";
  return value;
}
