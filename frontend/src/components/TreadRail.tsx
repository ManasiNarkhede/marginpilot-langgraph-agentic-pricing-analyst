import { INTENT_LABELS, toolLabel } from "../labels";
import type { StepEvent } from "../types";

export type RailState = "running" | "paused" | "failed" | "done";

/** The agent's steps as tread blocks, in the order they happened. */
export function TreadRail({ steps, state }: { steps: StepEvent[]; state: RailState }) {
  if (!steps.length && state === "done") return null;
  return (
    <ol className="tread" aria-label="What MarginPilot did">
      {steps.map((step, i) => (
        <li key={i} className={`tread-step tread-step--${tone(step)}`}>
          <Lug />
          <span>{describe(step)}</span>
        </li>
      ))}
      {state === "running" && (
        <li className="tread-step tread-step--active">
          <Lug />
          <span>Working</span>
        </li>
      )}
      {state === "paused" && (
        <li className="tread-step tread-step--paused">
          <Lug />
          <span>Waiting for a decision</span>
        </li>
      )}
    </ol>
  );
}

/** A slanted tread block, as on a directional tyre tread. */
function Lug() {
  return (
    <svg className="lug" viewBox="0 0 14 10" aria-hidden="true">
      <path d="M5 0h9l-5 10H0z" />
    </svg>
  );
}

function tone(step: StepEvent): string {
  return step.type === "validator" ? "warn" : "done";
}

function describe(step: StepEvent): string {
  switch (step.type) {
    case "route":
      return `Read as ${INTENT_LABELS[step.intent] ?? step.intent}`;
    case "tool_call":
      return `Ran ${toolLabel(step.name)}`;
    case "tool_result":
      return `Result ${step.id}`;
    case "validator": {
      const count = step.unsupported.length + step.unknown_citations.length;
      return `Rechecking ${count} untraced ${count === 1 ? "number" : "numbers"}`;
    }
  }
}
