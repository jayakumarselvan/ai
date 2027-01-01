import { describe, expect, it } from "vitest";

import { checkKbFile, isActive, MAX_BENCHMARK_BYTES, MAX_KB_FILE_BYTES } from "./kb";

describe("checkKbFile", () => {
  it("accepts supported documents", () => {
    for (const name of ["a.pdf", "a.HTML", "a.docx", "a.md", "a.txt", "a.pptx"]) {
      expect(checkKbFile("document", { name, size: 10 })).toBeNull();
    }
  });

  it("rejects unsupported or oversized documents", () => {
    expect(checkKbFile("document", { name: "a.exe", size: 10 })).not.toBeNull();
    expect(checkKbFile("document", { name: "a.pdf", size: MAX_KB_FILE_BYTES + 1 })).not.toBeNull();
  });

  it("accepts only a small JSON benchmark", () => {
    expect(checkKbFile("benchmark", { name: "b.json", size: 10 })).toBeNull();
    expect(checkKbFile("benchmark", { name: "b.txt", size: 10 })).not.toBeNull();
    expect(checkKbFile("benchmark", { name: "b.json", size: MAX_BENCHMARK_BYTES + 1 })).not.toBeNull();
  });
});

describe("isActive", () => {
  it("is true only while a run is still going", () => {
    expect(isActive({ state: "running" })).toBe(true);
    expect(isActive({ state: "queued" })).toBe(true);
    expect(isActive({ state: "completed" })).toBe(false);
    expect(isActive({ state: null })).toBe(false);
  });
});
