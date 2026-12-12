import { readEvents } from "./sse";
import type { AgentEvent, Me, ThreadView } from "./types";

const BASE = import.meta.env.VITE_API_URL ?? "/api";

export class ApiError extends Error {
  constructor(
    readonly status: number,
    message: string,
  ) {
    super(message);
  }
}

async function request(key: string, path: string, body?: unknown): Promise<Response> {
  const response = await fetch(BASE + path, {
    method: body === undefined ? "GET" : "POST",
    headers: { "X-API-Key": key, "Content-Type": "application/json" },
    body: body === undefined ? undefined : JSON.stringify(body),
  });
  if (!response.ok) {
    const detail = await response.json().then((b) => b.detail, () => undefined);
    throw new ApiError(response.status, typeof detail === "string" ? detail : response.statusText);
  }
  return response;
}

export function client(key: string) {
  return {
    me: async (): Promise<Me> => (await request(key, "/me")).json(),
    thread: async (id: string): Promise<ThreadView> =>
      (await request(key, `/threads/${encodeURIComponent(id)}`)).json(),
    chat: async (message: string, threadId?: string): Promise<AsyncGenerator<AgentEvent>> =>
      readEvents(await request(key, "/chat", { message, thread_id: threadId ?? null })),
    resume: async (threadId: string, value: unknown): Promise<AsyncGenerator<AgentEvent>> =>
      readEvents(await request(key, `/threads/${encodeURIComponent(threadId)}/resume`, { value })),
  };
}

export type Client = ReturnType<typeof client>;
