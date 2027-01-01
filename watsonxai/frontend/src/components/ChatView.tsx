import { Attachment, Close, DocumentPdf, Send, StopFilled } from "@carbon/icons-react";
import { Button, IconButton, InlineLoading, InlineNotification, TextArea } from "@carbon/react";
import { useCallback, useEffect, useRef, useState } from "react";
import ReactMarkdown from "react-markdown";

import { ApiError, isAbort, streamChat, streamRag } from "../api/client";
import { checkPdf, extractDocument, type ExtractedDocument } from "../api/documents";
import { checkImage, IMAGE_TYPES, readImage, storedQuestion, toApiMessages } from "../api/images";
import { appendTurn, createSession, loadMessages } from "../api/sessions";
import type { ChatMessage, ChatMode, SessionSummary, Usage } from "../api/types";

interface Props {
  sessionId: string | null;
  mode: ChatMode;
  modelId: string | null;
  /** The AutoAI RAG run to answer from. Only used when mode is "rag". */
  ragRunId: string | null;
  supportsImages: boolean;
  temperature: number;
  maxTokens: number;
  onSessionCreated: (session: SessionSummary) => void;
  onTurnSaved: () => void;
}

const TITLE_LENGTH = 40;

export default function ChatView({ sessionId, mode, modelId, ragRunId, supportsImages, temperature, maxTokens, onSessionCreated, onTurnSaved }: Props) {
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [draft, setDraft] = useState("");
  const [pendingImage, setPendingImage] = useState<{ url: string; name: string } | null>(null);
  const fileRef = useRef<HTMLInputElement | null>(null);
  const [pendingDocument, setPendingDocument] = useState<ExtractedDocument | null>(null);
  const [readingDocument, setReadingDocument] = useState<string | null>(null);
  const pdfRef = useRef<HTMLInputElement | null>(null);
  const documentAbortRef = useRef<AbortController | null>(null);
  const [streaming, setStreaming] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const abortRef = useRef<AbortController | null>(null);
  const ownedSessionRef = useRef<string | null>(null);
  const endRef = useRef<HTMLDivElement | null>(null);

  // Load the stored messages when another chat is selected. A chat this view just created is skipped,
  // because its messages are already on screen.
  useEffect(() => {
    if (sessionId !== null && ownedSessionRef.current === sessionId) return;
    ownedSessionRef.current = null;
    abortRef.current?.abort();
    setError(null);
    if (sessionId === null) {
      setMessages([]);
      return;
    }
    let cancelled = false;
    loadMessages(sessionId)
      .then((loaded) => {
        if (!cancelled) setMessages(loaded);
      })
      .catch((caught) => {
        if (!cancelled) {
          setMessages([]);
          setError(caught instanceof ApiError ? caught.message : "The chat could not be loaded.");
        }
      });
    return () => {
      cancelled = true;
    };
  }, [sessionId]);

  useEffect(() => {
    endRef.current?.scrollIntoView({ block: "end" });
  }, [messages]);

  // An attached image is dropped when the selected model cannot read images.
  useEffect(() => {
    if (!supportsImages) setPendingImage(null);
  }, [supportsImages]);

  // Stop reading a document when the view goes away.
  useEffect(() => () => documentAbortRef.current?.abort(), []);

  const attachDocument = async (file: File | undefined) => {
    if (!file) return;
    const problem = checkPdf(file);
    if (problem) {
      setError(problem);
      return;
    }
    const controller = new AbortController();
    documentAbortRef.current = controller;
    setError(null);
    setPendingDocument(null);
    setReadingDocument(file.name);
    try {
      setPendingDocument(await extractDocument(file, controller.signal));
    } catch (caught) {
      if (!isAbort(caught)) setError(caught instanceof ApiError ? caught.message : "The document could not be read.");
    } finally {
      setReadingDocument(null);
      documentAbortRef.current = null;
    }
  };

  const attach = async (file: File | undefined) => {
    if (!file) return;
    const problem = checkImage(file);
    if (problem) {
      setError(problem);
      return;
    }
    try {
      setPendingImage({ url: await readImage(file), name: file.name });
      setError(null);
    } catch {
      setError("The image could not be read.");
    }
  };

  const run = useCallback(
    async (history: ChatMessage[], id: string) => {
      const ragId = mode === "rag" ? ragRunId : null;
      if (!modelId || (mode === "rag" && !ragId)) return;
      setError(null);
      setStreaming(true);
      setMessages([...history, { role: "assistant", content: "" }]);
      const controller = new AbortController();
      abortRef.current = controller;
      let answer = "";
      let usage: Usage | undefined;
      const handlers = {
        onToken: (text: string) => {
          answer += text;
          setMessages([...history, { role: "assistant", content: answer }]);
        },
        onUsage: (received: Usage) => {
          usage = received;
        },
      };
      try {
        if (ragId) {
          const ragMessages = history.map((m) => ({ role: m.role === "assistant" ? ("assistant" as const) : ("user" as const), content: m.content }));
          await streamRag({ run_id: ragId, messages: ragMessages }, handlers, controller.signal);
        } else {
          await streamChat(
            { model_id: modelId, messages: toApiMessages(history, supportsImages), temperature, max_tokens: maxTokens },
            handlers,
            controller.signal,
          );
        }
      } catch (caught) {
        if (!isAbort(caught)) setError(caught instanceof ApiError ? caught.message : "Something went wrong. Try again.");
      } finally {
        setStreaming(false);
        abortRef.current = null;
      }
      if (answer) {
        setMessages([...history, { role: "assistant", content: answer }]);
        try {
          await appendTurn(id, storedQuestion(history[history.length - 1]), answer, usage);
          onTurnSaved();
        } catch (caught) {
          setError(caught instanceof ApiError ? `The answer was not saved to history. ${caught.message}` : "The answer was not saved to history.");
        }
      } else {
        setMessages(history);
      }
    },
    [mode, modelId, ragRunId, supportsImages, temperature, maxTokens, onTurnSaved],
  );

  const canChat = modelId !== null && (mode !== "rag" || ragRunId !== null);

  const send = async () => {
    const text = draft.trim();
    if (!text || streaming || readingDocument || !canChat || !modelId) return;
    const image = pendingImage?.url;
    const document = pendingDocument ?? undefined;
    setDraft("");
    setPendingImage(null);
    setPendingDocument(null);
    let id = sessionId;
    if (id === null) {
      const title = text.length > TITLE_LENGTH ? `${text.slice(0, TITLE_LENGTH)}…` : text;
      try {
        const created = await createSession(title, mode, modelId);
        ownedSessionRef.current = created.id;
        id = created.id;
        onSessionCreated(created);
      } catch (caught) {
        setDraft(text);
        if (image) setPendingImage({ url: image, name: "Image" });
        if (document) setPendingDocument(document);
        setError(caught instanceof ApiError ? caught.message : "The chat could not be started.");
        return;
      }
    }
    const sent: ChatMessage = {
      role: "user",
      content: text,
      ...(image ? { image } : {}),
      ...(document ? { document: { name: document.name, text: document.text } } : {}),
    };
    await run([...messages, sent], id);
  };

  const retry = () => {
    if (sessionId !== null) void run(messages, sessionId);
  };

  const lastIsUser = messages.length > 0 && messages[messages.length - 1].role === "user";

  return (
    <section className="chat" aria-label="Conversation">
      <div className="chat__log" role="log" aria-live="polite" aria-relevant="additions text">
        {messages.length === 0 ? (
          <div className="chat__empty">
            <h1>How can I help?</h1>
            <p>Ask a question to start a chat.</p>
          </div>
        ) : (
          messages.map((message, index) => (
            <article
              key={index}
              className={`message message--${message.role}`}
              aria-label={message.role === "user" ? "You" : "Assistant"}
            >
              {message.role === "assistant" ? (
                message.content === "" && streaming ? (
                  <span className="message__pending">Thinking…</span>
                ) : (
                  <ReactMarkdown>{message.content}</ReactMarkdown>
                )
              ) : (
                <>
                  {message.image && <img className="message__image" src={message.image} alt="Attached by you" />}
                  {message.document && (
                    <p className="message__document">
                      <DocumentPdf /> {message.document.name}
                    </p>
                  )}
                  <p className="message__text">{message.content}</p>
                </>
              )}
            </article>
          ))
        )}
        <div ref={endRef} />
      </div>

      {error && (
        <div className="chat__error">
          <InlineNotification kind="error" title="Could not get an answer." subtitle={error} lowContrast hideCloseButton />
          {lastIsUser && (
            <Button kind="tertiary" size="sm" onClick={retry}>
              Retry
            </Button>
          )}
        </div>
      )}

      {pendingImage && (
        <div className="composer__attachment">
          <img src={pendingImage.url} alt="Image to send" />
          <span>{pendingImage.name}</span>
          <IconButton label="Remove image" kind="ghost" size="sm" onClick={() => setPendingImage(null)}>
            <Close />
          </IconButton>
        </div>
      )}

      {readingDocument && (
        <div className="composer__attachment">
          <InlineLoading description={`Reading ${readingDocument}…`} />
          <IconButton label="Cancel reading" kind="ghost" size="sm" onClick={() => documentAbortRef.current?.abort()}>
            <Close />
          </IconButton>
        </div>
      )}
      {pendingDocument && (
        <div className="composer__attachment">
          <DocumentPdf />
          <span>
            {pendingDocument.name}
            {pendingDocument.truncated ? " (only the first part is used)" : ""}
          </span>
          <IconButton label="Remove document" kind="ghost" size="sm" onClick={() => setPendingDocument(null)}>
            <Close />
          </IconButton>
        </div>
      )}

      <form
        className="composer"
        onSubmit={(event) => {
          event.preventDefault();
          void send();
        }}
      >
        {mode === "chat" && supportsImages && (
          <>
            <input
              ref={fileRef}
              type="file"
              accept={IMAGE_TYPES.join(",")}
              hidden
              onChange={(event) => {
                void attach(event.target.files?.[0]);
                event.target.value = "";
              }}
            />
            <IconButton label="Attach an image" kind="ghost" disabled={streaming} onClick={() => fileRef.current?.click()}>
              <Attachment />
            </IconButton>
          </>
        )}
        {mode === "chat" && (
          <>
            <input
              ref={pdfRef}
              type="file"
              accept="application/pdf"
              hidden
              onChange={(event) => {
                void attachDocument(event.target.files?.[0]);
                event.target.value = "";
              }}
            />
            <IconButton label="Attach a PDF" kind="ghost" disabled={streaming || readingDocument !== null} onClick={() => pdfRef.current?.click()}>
              <DocumentPdf />
            </IconButton>
          </>
        )}
        <TextArea
          id="composer-input"
          labelText="Message"
          hideLabel
          placeholder={
            !modelId
              ? "Waiting for models to load…"
              : !canChat
                ? "Pick a run that is ready to chat. Start one in the knowledge base."
                : "Type a message. Enter sends, Shift+Enter adds a line."
          }
          rows={2}
          value={draft}
          disabled={!canChat}
          onChange={(event: React.ChangeEvent<HTMLTextAreaElement>) => setDraft(event.target.value)}
          onKeyDown={(event: React.KeyboardEvent) => {
            if (event.key === "Enter" && !event.shiftKey) {
              event.preventDefault();
              void send();
            }
          }}
        />
        {streaming ? (
          <IconButton label="Stop generating" kind="danger--tertiary" onClick={() => abortRef.current?.abort()}>
            <StopFilled />
          </IconButton>
        ) : (
          <IconButton
            label="Send message"
            kind="primary"
            type="submit"
            disabled={draft.trim() === "" || !canChat || readingDocument !== null}
          >
            <Send />
          </IconButton>
        )}
      </form>
    </section>
  );
}
