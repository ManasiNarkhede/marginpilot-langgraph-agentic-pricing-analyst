import { useState } from "react";
import type { Grounding, ToolResult } from "../types";
import { AnswerText } from "./AnswerText";
import { Sources } from "./Sources";

/** An answer with its number-check badge; citing a result opens its tables and chart below. */
export function AnswerBlock({ text, results, grounding }: { text: string; results: ToolResult[]; grounding: Grounding | null }) {
  const [openId, setOpenId] = useState<string | null>(null);
  const open = results.find((r) => r.id === openId);
  return (
    <div className="answer">
      <AnswerText text={text} results={results} openId={openId} onCite={(id) => setOpenId(openId === id ? null : id)} />
      {grounding && <GroundingBadge grounding={grounding} />}
      {open && <Sources result={open} />}
    </div>
  );
}

export function GroundingBadge({ grounding }: { grounding: Grounding }) {
  if (grounding.ok) {
    return (
      <p className="badge badge--ok">
        <span aria-hidden="true">✓</span> Every number traced to a tool result
      </p>
    );
  }
  const untraced = [...grounding.unsupported, ...grounding.unknown_citations];
  return (
    <p className="badge badge--warn">
      <span className="dot dot--red" aria-hidden="true" />
      Not traced to a tool result: {untraced.join(", ")}
    </p>
  );
}
