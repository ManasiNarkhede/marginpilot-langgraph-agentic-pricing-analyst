import { readEvents } from "./sse";
import type { AgentEvent, Me, ThreadView } from "./types";

const BASE = import.meta.env.VITE_API_URL ?? "/api";

/** An API key, or (when the API allows local sign-in) the name of a configured user. */
export type Credentials = { key: string } | { localUser: string };

export class ApiError extends Error {
  constructor(
    readonly status: number,
    message: string,
  ) {
    super(message);
  }
}

async function request(credentials: Credentials, path: string, body?: unknown): Promise<Response> {
  const headers: Record<string, string> = { "Content-Type": "application/json" };
  if ("key" in credentials) headers["X-API-Key"] = credentials.key;
  else headers["X-Local-User"] = credentials.localUser;
  const response = await fetch(BASE + path, {
    method: body === undefined ? "GET" : "POST",
    headers,
    body: body === undefined ? undefined : JSON.stringify(body),
  });
  if (!response.ok) {
    const detail = await response.json().then((b) => b.detail, () => undefined);
    throw new ApiError(response.status, typeof detail === "string" ? detail : response.statusText);
  }
  return response;
}

/** Users this app may sign in as without a key, or null when local sign-in is off. */
export async function localUsers(): Promise<Me[] | null> {
  const response = await fetch(BASE + "/local-users");
  return response.ok ? response.json() : null;
}

export function client(credentials: Credentials) {
  return {
    me: async (): Promise<Me> => (await request(credentials, "/me")).json(),
    thread: async (id: string): Promise<ThreadView> =>
      (await request(credentials, `/threads/${encodeURIComponent(id)}`)).json(),
    chat: async (message: string, threadId?: string): Promise<AsyncGenerator<AgentEvent>> =>
      readEvents(await request(credentials, "/chat", { message, thread_id: threadId ?? null })),
    resume: async (threadId: string, value: unknown): Promise<AsyncGenerator<AgentEvent>> =>
      readEvents(await request(credentials, `/threads/${encodeURIComponent(threadId)}/resume`, { value })),
  };
}

export type Client = ReturnType<typeof client>;
