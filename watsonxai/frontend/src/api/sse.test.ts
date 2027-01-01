import { describe, expect, it } from "vitest";

import { SseParser } from "./sse";

describe("SseParser", () => {
  it("parses complete events", () => {
    const parser = new SseParser();
    const events = parser.push('id: 1\nevent: message\ndata: {"a":1}\n\nid: 2\ndata: {"a":2}\n\n');
    expect(events).toEqual([
      { event: "message", data: '{"a":1}' },
      { event: "message", data: '{"a":2}' },
    ]);
  });

  it("handles events split across chunks and CRLF line endings", () => {
    const parser = new SseParser();
    expect(parser.push("event: message\r\nda")).toEqual([]);
    expect(parser.push('ta: {"a":1}\r\n\r\n')).toEqual([{ event: "message", data: '{"a":1}' }]);
  });

  it("reports the error event name and ignores comments", () => {
    const parser = new SseParser();
    const events = parser.push(': keep-alive\nevent: error\ndata: {"error":"x"}\n\n');
    expect(events).toEqual([{ event: "error", data: '{"error":"x"}' }]);
  });

  it("joins multi-line data", () => {
    const parser = new SseParser();
    expect(parser.push("data: a\ndata: b\n\n")).toEqual([{ event: "message", data: "a\nb" }]);
  });
});
