export type Role = "system" | "user" | "assistant";

export interface ChatMessage {
  role: Role;
  content: string;
  /** Data URL of an attached image. Kept in memory only, history stores text. */
  image?: string;
  /** Text extracted from an attached PDF. Kept in memory only, history stores text. */
  document?: { name: string; text: string };
}

export type ApiContentPart = { type: "text"; text: string } | { type: "image_url"; image_url: { url: string } };

export interface ApiMessage {
  role: Role;
  content: string | ApiContentPart[];
}

export interface ModelInfo {
  model_id: string;
  label: string;
  provider: string | null;
  supports_images: boolean;
}

export interface Usage {
  prompt_tokens: number;
  completion_tokens: number;
  total_tokens: number;
}

export interface RagChatRequest {
  run_id: string;
  messages: { role: "user" | "assistant"; content: string }[];
}

export interface ChatRequest {
  model_id: string;
  messages: ApiMessage[];
  temperature?: number;
  max_tokens?: number;
}

export type ChatMode = "chat" | "rag";

export interface SessionSummary {
  id: string;
  title: string;
  mode: ChatMode;
  updatedAt: number;
}
