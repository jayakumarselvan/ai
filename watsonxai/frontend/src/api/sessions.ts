// Chat history. The server keeps an index in MongoDB and stores the messages in watsonx prompt sessions.
import { apiJson } from "./client";
import type { ChatMessage, ChatMode, SessionSummary, Usage } from "./types";

interface SessionDto {
  id: string;
  title: string;
  mode: ChatMode;
  updated_at: number;
}

function toSummary(dto: SessionDto): SessionSummary {
  return { id: dto.id, title: dto.title, mode: dto.mode, updatedAt: dto.updated_at };
}

export async function listSessions(): Promise<SessionSummary[]> {
  return (await apiJson<SessionDto[]>("/api/sessions")).map(toSummary);
}

export async function createSession(title: string, mode: ChatMode, modelId: string): Promise<SessionSummary> {
  const dto = await apiJson<SessionDto>("/api/sessions", {
    method: "POST",
    body: JSON.stringify({ title, mode, model_id: modelId }),
  });
  return toSummary(dto);
}

export async function renameSession(id: string, title: string): Promise<void> {
  await apiJson(`/api/sessions/${encodeURIComponent(id)}`, { method: "PATCH", body: JSON.stringify({ title }) });
}

export async function deleteSession(id: string): Promise<void> {
  await apiJson(`/api/sessions/${encodeURIComponent(id)}`, { method: "DELETE" });
}

export async function loadMessages(id: string): Promise<ChatMessage[]> {
  return apiJson<ChatMessage[]>(`/api/sessions/${encodeURIComponent(id)}/messages`);
}

export async function appendTurn(id: string, question: string, answer: string, usage?: Usage): Promise<void> {
  await apiJson(`/api/sessions/${encodeURIComponent(id)}/turns`, {
    method: "POST",
    body: JSON.stringify({
      question,
      answer,
      prompt_tokens: usage?.prompt_tokens ?? 0,
      completion_tokens: usage?.completion_tokens ?? 0,
    }),
  });
}
