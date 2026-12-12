import { describe, expect, it } from "vitest";
import { readEvents, splitEvents } from "./sse";

const frame = (event: object) => `event: x\ndata: ${JSON.stringify(event)}\n\n`;

describe("splitEvents", () => {
  it("returns complete events and keeps a partial one", () => {
    const buffer = frame({ type: "route", intent: "analysis" }) + 'event: x\ndata: {"type":"tool';
    const { events, rest } = splitEvents(buffer);
    expect(events).toEqual([{ type: "route", intent: "analysis" }]);
    expect(rest).toBe('event: x\ndata: {"type":"tool');
  });

  it("accepts CRLF line endings", () => {
    const { events } = splitEvents('data: {"type":"error","message":"m"}\r\n\r\n');
    expect(events).toEqual([{ type: "error", message: "m" }]);
  });
});

describe("readEvents", () => {
  it("reassembles events split across network chunks", async () => {
    const text = frame({ type: "thread", thread_id: "t1" }) + frame({ type: "error", message: "boom" });
    const chunks = [text.slice(0, 17), text.slice(17, 50), text.slice(50)];
    const body = new ReadableStream({
      start(controller) {
        chunks.forEach((chunk) => controller.enqueue(new TextEncoder().encode(chunk)));
        controller.close();
      },
    });
    const seen = [];
    for await (const event of readEvents(new Response(body))) seen.push(event);
    expect(seen).toEqual([
      { type: "thread", thread_id: "t1" },
      { type: "error", message: "boom" },
    ]);
  });
});
