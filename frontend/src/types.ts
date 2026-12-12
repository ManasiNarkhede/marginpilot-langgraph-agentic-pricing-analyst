// Mirrors the event model in src/marginpilot/agent/events.py and the API in src/marginpilot/api/app.py.

export type Role = "viewer" | "analyst" | "approver";

export interface Me {
  user: string;
  role: Role;
}

export type Row = Record<string, string | number | boolean | null>;

export interface ToolResult {
  id: string;
  tool: string;
  args: Record<string, unknown>;
  rows: Record<string, Row[]>;
}

export interface Grounding {
  ok: boolean;
  unsupported: string[];
  unknown_citations: string[];
}

export type PendingRequest =
  | { type: "clarify"; question: string }
  | { type: "approve_report"; preview: string; grounded: boolean };

export type StepEvent =
  | { type: "route"; intent: string }
  | { type: "tool_call"; name: string; args: Record<string, unknown> }
  | { type: "tool_result"; id: string; tool: string }
  | ({ type: "validator" } & Grounding);

export interface Answer {
  type: "answer";
  text: string;
  grounding: Grounding | null;
  results: ToolResult[];
}

export type AgentEvent =
  | { type: "thread"; thread_id: string }
  | StepEvent
  | Answer
  | { type: "interrupt"; request: PendingRequest; results: ToolResult[] }
  | { type: "error"; message: string };

export type Entry =
  | { kind: "user"; text: string }
  | {
      kind: "agent";
      steps: StepEvent[];
      answer?: Answer;
      pending?: PendingRequest;
      pendingResults?: ToolResult[];
      error?: string;
      streaming: boolean;
    };

export type AgentEntry = Extract<Entry, { kind: "agent" }>;

export interface ThreadView {
  thread_id: string;
  messages: { role: "user" | "assistant"; text: string }[];
  pending: PendingRequest | null;
}
