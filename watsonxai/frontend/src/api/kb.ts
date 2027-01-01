// Knowledge base for "Chat with my docs": files in the space bucket and AutoAI RAG runs (billed by watsonx.ai).
import { apiJson } from "./client";

export const KB_EXTENSIONS = [".pdf", ".html", ".docx", ".md", ".txt", ".pptx"];
export const MAX_KB_FILE_BYTES = 20 * 1024 * 1024;
export const MAX_KB_FILES = 20;
export const MAX_BENCHMARK_BYTES = 1024 * 1024;

export type RunMetric = "faithfulness" | "answer_correctness";
export type RunState = "queued" | "pending" | "running" | "completed" | "failed" | "canceled";

export interface KbFile {
  name: string;
  size: number;
}

export interface KbFiles {
  documents: KbFile[];
  benchmark: KbFile | null;
}

export interface RunSummary {
  id: string;
  name: string | null;
  state: RunState | null;
  created_at: string | null;
  deployed: boolean;
}

export interface RunPattern {
  name: string | null;
  metrics: Record<string, number>;
  deployed: boolean;
}

export interface RunDetail extends RunSummary {
  step: string | null;
  /** Why a run failed, as reported by watsonx.ai. */
  failure: string | null;
  patterns: RunPattern[];
}

const ACTIVE_STATES: (RunState | null)[] = ["queued", "pending", "running"];

export function isActive(run: { state: RunState | null }): boolean {
  return ACTIVE_STATES.includes(run.state);
}

/** Returns an error message when the file cannot be uploaded, otherwise null. */
export function checkKbFile(kind: "document" | "benchmark", file: { name: string; size: number }): string | null {
  if (kind === "benchmark") {
    if (!file.name.toLowerCase().endsWith(".json")) return "The benchmark must be a JSON file.";
    if (file.size > MAX_BENCHMARK_BYTES) return "The benchmark file is larger than 1 MB.";
    return null;
  }
  const lower = file.name.toLowerCase();
  if (!KB_EXTENSIONS.some((extension) => lower.endsWith(extension))) return "Supported files are PDF, HTML, DOCX, MD, TXT and PPTX.";
  if (file.size > MAX_KB_FILE_BYTES) return "The file is larger than 20 MB.";
  return null;
}

export const listKbFiles = () => apiJson<KbFiles>("/api/kb/files");

export function uploadKbFile(kind: "document" | "benchmark", file: File): Promise<KbFile> {
  const form = new FormData();
  form.append("kind", kind);
  form.append("file", file);
  return apiJson<KbFile>("/api/kb/files", { method: "POST", body: form });
}

export const deleteKbFile = (kind: "document" | "benchmark", name: string) =>
  apiJson<void>(`/api/kb/files/${kind}/${encodeURIComponent(name)}`, { method: "DELETE" });

export const listRuns = () => apiJson<RunSummary[]>("/api/kb/runs");

export const getRun = (id: string) => apiJson<RunDetail>(`/api/kb/runs/${encodeURIComponent(id)}`);

export const startRun = (name: string, metric: RunMetric) =>
  apiJson<{ id: string }>("/api/kb/runs", { method: "POST", body: JSON.stringify({ name, metric }) });

export const deleteRun = (id: string) => apiJson<void>(`/api/kb/runs/${encodeURIComponent(id)}`, { method: "DELETE" });
