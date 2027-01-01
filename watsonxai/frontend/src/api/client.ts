import { SseParser } from "./sse";
import type { ChatRequest, ModelInfo, RagChatRequest, Usage } from "./types";

const API_BASE: string = import.meta.env.VITE_API_BASE_URL ?? "http://127.0.0.1:8000";

export class ApiError extends Error {}

export function isAbort(error: unknown): boolean {
  return error instanceof DOMException && error.name === "AbortError";
}

async function errorMessage(resp: Response): Promise<string> {
  try {
    const body = await resp.json();
    if (typeof body?.error === "string") return body.error;
  } catch {
    // fall through to the generic message
  }
  return resp.status === 422 ? "The request was not valid." : "Something went wrong. Try again.";
}

export async function apiJson<T>(path: string, init?: RequestInit): Promise<T> {
  let resp: Response;
  try {
    resp = await fetch(`${API_BASE}${path}`, {
      ...init,
      // FormData sets its own multipart content type.
      headers: typeof init?.body === "string" ? { "Content-Type": "application/json" } : undefined,
    });
  } catch {
    throw new ApiError("Cannot reach the server.");
  }
  if (!resp.ok) throw new ApiError(await errorMessage(resp));
  return (resp.status === 204 ? undefined : await resp.json()) as T;
}

export async function listModels(signal?: AbortSignal): Promise<ModelInfo[]> {
  let resp: Response;
  try {
    resp = await fetch(`${API_BASE}/api/models`, { signal });
  } catch (error) {
    if (isAbort(error)) throw error;
    throw new ApiError("Cannot reach the server.");
  }
  if (!resp.ok) throw new ApiError(await errorMessage(resp));
  return (await resp.json()) as ModelInfo[];
}

export interface StreamHandlers {
  onToken: (text: string) => void;
  onUsage?: (usage: Usage) => void;
}

export function streamChat(request: ChatRequest, handlers: StreamHandlers, signal?: AbortSignal): Promise<void> {
  return streamSse("/api/chat/stream", request, handlers, signal);
}

/** Chat with the RAG pattern deployed by an AutoAI RAG run. The server looks up the deployment itself. */
export function streamRag(request: RagChatRequest, handlers: StreamHandlers, signal?: AbortSignal): Promise<void> {
  return streamSse("/api/chat/rag", request, handlers, signal);
}

async function streamSse(path: string, body: unknown, handlers: StreamHandlers, signal?: AbortSignal): Promise<void> {
  let resp: Response;
  try {
    resp = await fetch(`${API_BASE}${path}`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
      signal,
    });
  } catch (error) {
    if (isAbort(error)) throw error;
    throw new ApiError("Cannot reach the server.");
  }
  if (!resp.ok) throw new ApiError(await errorMessage(resp));
  if (!resp.body) throw new ApiError("The server returned no data.");

  const reader = resp.body.getReader();
  const decoder = new TextDecoder();
  const parser = new SseParser();
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    for (const event of parser.push(decoder.decode(value, { stream: true }))) {
      if (event.event === "error") throw new ApiError("The model stream failed. Try again.");
      let chunk: { choices?: { delta?: { content?: string | null } }[]; usage?: Usage };
      try {
        chunk = JSON.parse(event.data);
      } catch {
        continue;
      }
      const text = chunk.choices?.[0]?.delta?.content;
      if (text) handlers.onToken(text);
      if (chunk.usage) handlers.onUsage?.(chunk.usage);
    }
  }
}
