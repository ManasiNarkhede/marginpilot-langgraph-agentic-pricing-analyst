import { formatCompact, formatNumber } from "../labels";
import type { Row } from "../types";

interface Props {
  title: string;
  rows: Row[];
  label: string;
  value: string;
}

const WIDTH = 560;
const LABEL_WIDTH = 150;
const VALUE_ROOM = 68; // space beyond each bar end for its value
const ROW = 30;
const BAR = 16;
const RADIUS = 4;

/** Horizontal bars from a zero baseline; gains and losses in the two validated diverging hues. */
export function BarChart({ title, rows, label, value }: Props) {
  const data = rows
    .map((row) => ({ name: String(row[label]).replaceAll("_", " "), value: Number(row[value]) }))
    .filter((d) => Number.isFinite(d.value));
  if (!data.length) return null;

  const min = Math.min(0, ...data.map((d) => d.value));
  const max = Math.max(0, ...data.map((d) => d.value));
  const left = LABEL_WIDTH + (min < 0 ? VALUE_ROOM : 8);
  const right = WIDTH - (max > 0 ? VALUE_ROOM : 8);
  const x = (v: number) => left + ((v - min) / (max - min || 1)) * (right - left);
  const zero = x(0);
  const height = data.length * ROW + 8;

  return (
    <figure className="chart">
      <figcaption>{title}</figcaption>
      <svg viewBox={`0 0 ${WIDTH} ${height}`} role="img" aria-label={title}>
        <line className="chart-zero" x1={zero} x2={zero} y1={0} y2={height} />
        {data.map((d, i) => {
          const y = i * ROW + (ROW - BAR) / 2 + 4;
          const end = x(d.value);
          const positive = d.value >= 0;
          return (
            <g key={d.name} className="chart-row">
              <title>{`${d.name}: ${formatNumber(d.value)}`}</title>
              <rect className="chart-hit" x={0} y={i * ROW + 4} width={WIDTH} height={ROW} />
              <text className="chart-label" x={LABEL_WIDTH - 8} y={y + BAR / 2} dominantBaseline="middle" textAnchor="end">
                {d.name}
              </text>
              {end !== zero && (
                <path className={positive ? "chart-bar chart-bar--gain" : "chart-bar chart-bar--loss"} d={barPath(zero, end, y)} />
              )}
              <text
                className="chart-value"
                x={positive ? end + 6 : end - 6}
                y={y + BAR / 2}
                dominantBaseline="middle"
                textAnchor={positive ? "start" : "end"}
              >
                {formatCompact(d.value)}
              </text>
            </g>
          );
        })}
      </svg>
    </figure>
  );
}

/** A bar from the baseline to its end, square at the baseline and rounded at the data end. */
function barPath(base: number, end: number, y: number): string {
  const r = Math.min(RADIUS, Math.abs(end - base), BAR / 2);
  const s = end >= base ? 1 : -1;
  return [
    `M${base} ${y}`,
    `H${end - s * r}`,
    `Q${end} ${y} ${end} ${y + r}`,
    `V${y + BAR - r}`,
    `Q${end} ${y + BAR} ${end - s * r} ${y + BAR}`,
    `H${base}Z`,
  ].join(" ");
}
