// PDF quick-ask. The server uploads the file, watsonx.ai extracts the text, and the browser polls until it is ready.
import { ApiError, apiJson } from "./client";

export const MAX_PDF_BYTES = 10 * 1024 * 1024;
const POLL_INTERVAL_MS = 2000;
const MAX_WAIT_MS = 3 * 60 * 1000;

export interface ExtractedDocument {
  name: string;
  text: string;
  truncated: boolean;
}

interface StatusResponse {
  status: "running" | "completed" | "failed";
  text?: string;
  truncated?: boolean;
}

/** Returns an error message when the file cannot be attached, otherwise null. */
export function checkPdf(file: { type: string; size: number }): string | null {
  if (file.type !== "application/pdf") return "Attach a PDF file.";
  if (file.size > MAX_PDF_BYTES) return "The PDF is larger than 10 MB.";
  return null;
}

function wait(ms: number, signal?: AbortSignal): Promise<void> {
  return new Promise((resolve, reject) => {
    const timer = setTimeout(resolve, ms);
    signal?.addEventListener(
      "abort",
      () => {
        clearTimeout(timer);
        reject(new DOMException("Aborted", "AbortError"));
      },
      { once: true },
    );
  });
}

export async function extractDocument(file: File, signal?: AbortSignal): Promise<ExtractedDocument> {
  const form = new FormData();
  form.append("file", file);
  const { id } = await apiJson<{ id: string }>("/api/documents", { method: "POST", body: form, signal });

  const deadline = Date.now() + MAX_WAIT_MS;
  while (Date.now() < deadline) {
    await wait(POLL_INTERVAL_MS, signal);
    const status = await apiJson<StatusResponse>(`/api/documents/${encodeURIComponent(id)}`, { signal });
    if (status.status === "completed") {
      return { name: file.name, text: status.text ?? "", truncated: status.truncated ?? false };
    }
    if (status.status === "failed") throw new ApiError("The document could not be read.");
  }
  throw new ApiError("Reading the document took too long. Try a smaller file.");
}
