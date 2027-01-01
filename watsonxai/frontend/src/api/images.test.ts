import { describe, expect, it } from "vitest";

import { checkPdf, MAX_PDF_BYTES } from "./documents";
import { checkImage, IMAGE_MARKER, MAX_IMAGE_BYTES, storedQuestion, toApiMessages } from "./images";

const withImage = { role: "user" as const, content: "What is this?", image: "data:image/png;base64,AAAA" };

describe("toApiMessages", () => {
  it("sends text and image parts when the model accepts images", () => {
    expect(toApiMessages([withImage], true)).toEqual([
      {
        role: "user",
        content: [
          { type: "text", text: "What is this?" },
          { type: "image_url", image_url: { url: "data:image/png;base64,AAAA" } },
        ],
      },
    ]);
  });

  it("drops images when the model does not accept them", () => {
    expect(toApiMessages([withImage, { role: "assistant", content: "A cat." }], false)).toEqual([
      { role: "user", content: "What is this?" },
      { role: "assistant", content: "A cat." },
    ]);
  });
});

describe("documents in requests", () => {
  const withDocument = { role: "user" as const, content: "What is the code word?", document: { name: "a.pdf", text: "Code: PINEAPPLE" } };

  it("puts the extracted text before the question", () => {
    expect(toApiMessages([withDocument], false)).toEqual([
      { role: "user", content: 'Document "a.pdf":\nCode: PINEAPPLE\n\nQuestion: What is the code word?' },
    ]);
  });

  it("keeps the document text next to an image", () => {
    const [message] = toApiMessages([{ ...withDocument, image: "data:image/png;base64,AAAA" }], true);
    expect(message.content).toHaveLength(2);
  });
});

describe("storedQuestion", () => {
  it("adds a marker for each attachment and none otherwise", () => {
    expect(storedQuestion(withImage)).toBe(`${IMAGE_MARKER} What is this?`);
    expect(storedQuestion({ role: "user", content: "Hi" })).toBe("Hi");
    expect(storedQuestion({ role: "user", content: "Hi", document: { name: "a.pdf", text: "x" } })).toBe("[Document: a.pdf] Hi");
  });
});

describe("checkPdf", () => {
  it("accepts PDFs within the limit and rejects others", () => {
    expect(checkPdf({ type: "application/pdf", size: 1000 })).toBeNull();
    expect(checkPdf({ type: "text/plain", size: 1000 })).not.toBeNull();
    expect(checkPdf({ type: "application/pdf", size: MAX_PDF_BYTES + 1 })).not.toBeNull();
  });
});

describe("checkImage", () => {
  it("accepts allowed types within the size limit", () => {
    expect(checkImage({ type: "image/png", size: 1000 })).toBeNull();
  });

  it("rejects other types and large files", () => {
    expect(checkImage({ type: "image/svg+xml", size: 1000 })).not.toBeNull();
    expect(checkImage({ type: "image/png", size: MAX_IMAGE_BYTES + 1 })).not.toBeNull();
  });
});
