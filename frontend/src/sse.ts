import type { AgentEvent } from "./types";

/** Split a server-sent-events buffer into complete events and the unfinished remainder. */
export function splitEvents(buffer: string): { events: AgentEvent[]; rest: string } {
  const blocks = buffer.replace(/\r\n/g, "\n").split("\n\n");
  const rest = blocks.pop() ?? "";
  const events = blocks.flatMap((block) => {
    const data = block
      .split("\n")
      .filter((line) => line.startsWith("data:"))
      .map((line) => line.slice(5).trimStart())
      .join("\n");
    return data ? [JSON.parse(data) as AgentEvent] : [];
  });
  return { events, rest };
}

/** Events from a streaming response, as they arrive. (EventSource cannot POST or send headers.) */
export async function* readEvents(response: Response): AsyncGenerator<AgentEvent> {
  if (!response.body) return;
  const reader = response.body.pipeThrough(new TextDecoderStream()).getReader();
  let buffer = "";
  for (;;) {
    const { value, done } = await reader.read();
    if (done) break;
    const { events, rest } = splitEvents(buffer + value);
    buffer = rest;
    yield* events;
  }
}
