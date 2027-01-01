import type { ApiMessage, ChatMessage } from "./types";

export const IMAGE_TYPES = ["image/png", "image/jpeg", "image/webp", "image/gif"];
export const MAX_IMAGE_BYTES = 4 * 1024 * 1024;
export const IMAGE_MARKER = "[Image attached]";

/** Returns an error message when the file cannot be attached, otherwise null. */
export function checkImage(file: { type: string; size: number }): string | null {
  if (!IMAGE_TYPES.includes(file.type)) return "Attach a PNG, JPEG, WebP or GIF image.";
  if (file.size > MAX_IMAGE_BYTES) return "The image is larger than 4 MB.";
  return null;
}

export function readImage(file: File): Promise<string> {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(String(reader.result));
    reader.onerror = () => reject(new Error("The image could not be read."));
    reader.readAsDataURL(file);
  });
}

/** The question, preceded by the extracted text of an attached PDF. */
function textWithDocument(message: ChatMessage): string {
  return message.document
    ? `Document "${message.document.name}":\n${message.document.text}\n\nQuestion: ${message.content}`
    : message.content;
}

/** Builds the request messages. Images are sent only when the model accepts them. */
export function toApiMessages(messages: ChatMessage[], withImages: boolean): ApiMessage[] {
  return messages.map((message) =>
    withImages && message.image
      ? {
          role: message.role,
          content: [
            { type: "text", text: textWithDocument(message) },
            { type: "image_url", image_url: { url: message.image } },
          ],
        }
      : { role: message.role, content: textWithDocument(message) },
  );
}

/** History stores text only, so an attachment turn is saved with a marker in front of the question. */
export function storedQuestion(message: ChatMessage): string {
  const markers = [
    message.image ? IMAGE_MARKER : "",
    message.document ? `[Document: ${message.document.name}]` : "",
  ].filter(Boolean);
  return [...markers, message.content].join(" ");
}
