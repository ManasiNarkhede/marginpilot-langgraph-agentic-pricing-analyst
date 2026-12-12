import { type FormEvent, useState } from "react";
import type { Me, PendingRequest, ToolResult } from "../types";
import { AnswerBlock } from "./AnswerBlock";

interface Props {
  request: PendingRequest;
  results: ToolResult[];
  me: Me;
  threadId?: string;
  onDecide: (label: string, value: unknown) => void;
}

/** A pause in the conversation: a clarifying question, or a report waiting for approval. */
export function DecisionCard({ request, results, me, threadId, onDecide }: Props) {
  const [text, setText] = useState("");
  const [revising, setRevising] = useState(false);

  const submit = (event: FormEvent, label: (t: string) => string, value: (t: string) => unknown) => {
    event.preventDefault();
    if (text.trim()) onDecide(label(text.trim()), value(text.trim()));
  };

  if (request.type === "clarify") {
    return (
      <section className="decision" aria-label="Question from MarginPilot">
        <p className="eyebrow">
          <span className="dot dot--yellow" aria-hidden="true" /> Needs one detail
        </p>
        <p className="decision-question">{request.question}</p>
        <form className="inline-form" onSubmit={(e) => submit(e, (t) => t, (t) => t)}>
          <input aria-label="Your answer" value={text} onChange={(e) => setText(e.target.value)} autoFocus />
          <button className="button button--primary" disabled={!text.trim()}>
            Send answer
          </button>
        </form>
      </section>
    );
  }

  return (
    <section className="decision" aria-label="Report waiting for approval">
      <p className="eyebrow">
        <span className="dot dot--yellow" aria-hidden="true" /> Report waiting for approval
      </p>
      <div className="report-preview">
        <AnswerBlock
          text={request.preview}
          results={results}
          grounding={{ ok: request.grounded, unsupported: [], unknown_citations: [] }}
        />
      </div>
      {me.role !== "approver" && (
        <p className="hint">
          An approver publishes this report. Send them the conversation id <code>{threadId}</code>.
        </p>
      )}
      {revising ? (
        <form
          className="inline-form"
          onSubmit={(e) => submit(e, (t) => `Request changes: ${t}`, (t) => ({ action: "revise", comment: t }))}
        >
          <input aria-label="What should change" value={text} onChange={(e) => setText(e.target.value)} autoFocus />
          <button className="button button--primary" disabled={!text.trim()}>
            Send changes
          </button>
          <button type="button" className="button" onClick={() => setRevising(false)}>
            Cancel
          </button>
        </form>
      ) : (
        <div className="actions">
          {me.role === "approver" && (
            <button className="button button--primary" onClick={() => onDecide("Publish report", { action: "approve" })}>
              Publish report
            </button>
          )}
          <button className="button" onClick={() => setRevising(true)}>
            Request changes
          </button>
          <button className="button button--quiet" onClick={() => onDecide("Reject report", { action: "reject" })}>
            Reject report
          </button>
        </div>
      )}
    </section>
  );
}
