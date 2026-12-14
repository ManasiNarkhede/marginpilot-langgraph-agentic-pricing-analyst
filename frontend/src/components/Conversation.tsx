import { type FormEvent, type KeyboardEvent, useEffect, useRef, useState } from "react";
import { ApiError, type Client } from "../api";
import type { AgentEntry, AgentEvent, Entry, Me, ThreadView } from "../types";
import { AnswerBlock } from "./AnswerBlock";
import { DecisionCard } from "./DecisionCard";
import { type RailState, TreadRail } from "./TreadRail";

const EXAMPLES = [
  "Why did Passenger margin in EU-W fall in 2025Q3 vs 2024Q3?",
  "Forecast Passenger demand in EU-W and UK for the next 8 weeks",
  "How price-sensitive are budget Passenger tyres in NA, and what if prices rise 5%?",
  "Which prices look wrong in 2026?",
  "How much discount can I give on budget tyres without approval?",
];

interface Props {
  api: Client;
  me: Me;
  users: Me[] | null; // local sign-in: the users to switch between; otherwise null
  onSwitchUser: (name: string) => void;
  onSignOut: () => void;
}

export function Conversation({ api, me, users, onSwitchUser, onSignOut }: Props) {
  const storageKey = `marginpilot.thread.${me.user}`;
  const [threadId, setThreadId] = useState<string | undefined>(() => localStorage.getItem(storageKey) ?? undefined);
  const [entries, setEntries] = useState<Entry[]>([]);
  const [busy, setBusy] = useState(false);
  const [notice, setNotice] = useState<string | null>(null);
  const [draft, setDraft] = useState("");
  const [openId, setOpenId] = useState("");
  const endRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    if (threadId) localStorage.setItem(storageKey, threadId);
    else localStorage.removeItem(storageKey);
  }, [storageKey, threadId]);

  useEffect(() => {
    if (threadId) void open(threadId); // reload the remembered conversation once, on mount
  }, []);

  useEffect(() => {
    // Statement body: scrollIntoView may return a promise, which React would treat as a cleanup function.
    endRef.current?.scrollIntoView({ block: "end" });
  }, [entries]);

  async function open(id: string) {
    try {
      const view = await api.thread(id);
      setThreadId(id);
      setEntries(fromTranscript(view));
      setNotice(null);
    } catch (e) {
      setNotice(openError(e));
    }
  }

  function updateLast(change: (entry: AgentEntry) => AgentEntry) {
    setEntries((list) => {
      const last = list.at(-1);
      return last?.kind === "agent" ? [...list.slice(0, -1), change(last)] : list;
    });
  }

  function apply(event: AgentEvent) {
    switch (event.type) {
      case "thread":
        setThreadId(event.thread_id);
        break;
      case "answer":
        updateLast((e) => ({ ...e, answer: event }));
        break;
      case "interrupt":
        updateLast((e) => ({ ...e, pending: event.request, pendingResults: event.results }));
        break;
      case "error":
        updateLast((e) => ({ ...e, error: event.message }));
        break;
      default:
        updateLast((e) => ({ ...e, steps: [...e.steps, event] }));
    }
  }

  async function run(userText: string, start: () => Promise<AsyncGenerator<AgentEvent>>) {
    setBusy(true);
    setNotice(null);
    setEntries((list) => [
      ...list.map(settlePending),
      { kind: "user", text: userText },
      { kind: "agent", steps: [], streaming: true },
    ]);
    try {
      for await (const event of await start()) apply(event);
    } catch (e) {
      updateLast((entry) => ({ ...entry, error: e instanceof ApiError ? e.message : "The MarginPilot API did not respond." }));
    } finally {
      updateLast((entry) => ({ ...entry, streaming: false }));
      setBusy(false);
    }
  }

  function ask(event: FormEvent | KeyboardEvent<HTMLTextAreaElement>) {
    event.preventDefault();
    const question = draft.trim();
    if (!question) return;
    setDraft("");
    void run(question, () => api.chat(question, threadId));
  }

  function decide(label: string, value: unknown) {
    if (threadId) void run(label, () => api.resume(threadId, value));
  }

  function startNew() {
    setThreadId(undefined);
    setEntries([]);
    setNotice(null);
  }

  const last = entries.at(-1);
  const paused = last?.kind === "agent" && Boolean(last.pending);

  return (
    <div className="app">
      <header className="topbar">
        <span className="wordmark">MarginPilot</span>
        <form
          className="open-thread"
          onSubmit={(e) => {
            e.preventDefault();
            if (openId.trim()) void open(openId.trim());
          }}
        >
          <input
            aria-label="Conversation id"
            placeholder="Conversation id"
            value={openId}
            onChange={(e) => setOpenId(e.target.value)}
          />
          <button className="button button--quiet">Open</button>
        </form>
        <button className="button" onClick={startNew} disabled={busy}>
          New conversation
        </button>
        {users ? (
          <label className="who">
            Signed in as
            <select value={me.user} onChange={(e) => onSwitchUser(e.target.value)} disabled={busy}>
              {users.map((u) => (
                <option key={u.user} value={u.user}>
                  {u.user} · {u.role}
                </option>
              ))}
            </select>
          </label>
        ) : (
          <>
            <span className="who">
              {me.user} · {me.role}
            </span>
            <button className="button button--quiet" onClick={onSignOut}>
              Sign out
            </button>
          </>
        )}
      </header>

      <main className="conversation" aria-live="polite" aria-busy={busy}>
        {threadId && (
          <p className="thread-id">
            Conversation <code>{threadId}</code>
            <button className="button button--quiet" onClick={() => navigator.clipboard?.writeText(threadId)}>
              Copy id
            </button>
          </p>
        )}
        {notice && (
          <p className="form-error" role="alert">
            {notice}
          </p>
        )}

        {entries.length === 0 && (
          <section className="empty">
            <h1>Ask about prices, margin, demand or data quality.</h1>
            <div className="examples">
              {EXAMPLES.map((example) => (
                <button key={example} className="example" onClick={() => setDraft(example)}>
                  {example}
                </button>
              ))}
            </div>
          </section>
        )}

        {entries.map((entry, i) =>
          entry.kind === "user" ? (
            <p key={i} className="question">
              {entry.text}
            </p>
          ) : (
            <article key={i} className="turn">
              <TreadRail steps={entry.steps} state={railState(entry)} />
              <div className="turn-body">
                {entry.answer && (
                  <AnswerBlock text={entry.answer.text} results={entry.answer.results} grounding={entry.answer.grounding} />
                )}
                {entry.error && (
                  <p className="badge badge--warn" role="alert">
                    <span className="dot dot--red" aria-hidden="true" />
                    {entry.error}
                  </p>
                )}
                {entry.pending && !entry.streaming && (
                  <DecisionCard
                    request={entry.pending}
                    results={entry.pendingResults ?? []}
                    me={me}
                    threadId={threadId}
                    onDecide={decide}
                  />
                )}
              </div>
            </article>
          ),
        )}
        <div ref={endRef} />
      </main>

      <form className="composer" onSubmit={ask}>
        <textarea
          aria-label="Your question"
          placeholder={paused ? "Answer the request above first" : "Ask a question"}
          value={draft}
          rows={2}
          disabled={busy || paused}
          onChange={(e) => setDraft(e.target.value)}
          onKeyDown={(e) => {
            if (e.key === "Enter" && !e.shiftKey) ask(e);
          }}
        />
        <button className="button button--primary" disabled={busy || paused || !draft.trim()}>
          Ask
        </button>
      </form>
    </div>
  );
}

/** Once a pause is answered its card goes away; a report draft stays in place as an answer. */
function settlePending(entry: Entry): Entry {
  if (entry.kind !== "agent" || !entry.pending) return entry;
  const draft = entry.pending.type === "approve_report" ? entry.pending : null;
  return {
    ...entry,
    pending: undefined,
    answer: draft
      ? {
          type: "answer",
          text: draft.preview,
          grounding: { ok: draft.grounded, unsupported: [], unknown_citations: [] },
          results: entry.pendingResults ?? [],
        }
      : entry.answer,
  };
}

function railState(entry: AgentEntry): RailState {
  if (entry.streaming) return "running";
  if (entry.pending) return "paused";
  return entry.error ? "failed" : "done";
}

/** Rebuild entries from a saved transcript (results are not reloaded, so ids show without sources). */
function fromTranscript(view: ThreadView): Entry[] {
  const entries: Entry[] = view.messages.map((m) =>
    m.role === "user"
      ? { kind: "user", text: m.text }
      : { kind: "agent", steps: [], streaming: false, answer: { type: "answer", text: m.text, grounding: null, results: [] } },
  );
  if (view.pending) {
    const last = entries.at(-1);
    if (last?.kind === "agent" && view.pending.type === "approve_report") {
      // The last reply is the draft itself; the approval card shows it.
      entries[entries.length - 1] = { ...last, answer: undefined, pending: view.pending };
    } else {
      entries.push({ kind: "agent", steps: [], streaming: false, pending: view.pending });
    }
  }
  return entries;
}

function openError(e: unknown): string {
  if (e instanceof ApiError && e.status === 404) return "No conversation has that id.";
  if (e instanceof ApiError && e.status === 403) return "That conversation belongs to another user.";
  return "The conversation could not be loaded. Check that the API is running.";
}
