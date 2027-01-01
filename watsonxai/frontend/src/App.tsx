import { Asleep, Light, Settings } from "@carbon/icons-react";
import {
  ContentSwitcher,
  Dropdown,
  Header,
  HeaderGlobalAction,
  HeaderGlobalBar,
  HeaderName,
  InlineNotification,
  Switch,
  Theme,
} from "@carbon/react";
import { useCallback, useEffect, useState } from "react";

import { ApiError, isAbort, listModels } from "./api/client";
import { listRuns, type RunSummary } from "./api/kb";
import { deleteSession, listSessions, renameSession } from "./api/sessions";
import type { ChatMode, ModelInfo, SessionSummary } from "./api/types";
import ChatView from "./components/ChatView";
import KnowledgeBaseView from "./components/KnowledgeBaseView";
import SettingsModal, { type GenerationSettings } from "./components/SettingsModal";
import Sidebar from "./components/Sidebar";

const DEFAULT_MODEL = "ibm/granite-4-h-small";

function preferredTheme(): "g10" | "g100" {
  return window.matchMedia("(prefers-color-scheme: dark)").matches ? "g100" : "g10";
}

export default function App() {
  const [theme, setTheme] = useState<"g10" | "g100">(preferredTheme);
  const [view, setView] = useState<"chat" | "kb">("chat");
  const [sessions, setSessions] = useState<SessionSummary[]>([]);
  const [activeId, setActiveId] = useState<string | null>(null);
  const [models, setModels] = useState<ModelInfo[]>([]);
  const [modelId, setModelId] = useState<string | null>(null);
  const [modelError, setModelError] = useState<string | null>(null);
  const [mode, setMode] = useState<ChatMode>("chat");
  const [settings, setSettings] = useState<GenerationSettings>({ temperature: 0.7, maxTokens: 1024 });
  const [settingsOpen, setSettingsOpen] = useState(false);
  const [historyError, setHistoryError] = useState<string | null>(null);
  const [ragRuns, setRagRuns] = useState<RunSummary[]>([]);
  const [ragRunId, setRagRunId] = useState<string | null>(null);
  const [ragError, setRagError] = useState<string | null>(null);

  const refreshSessions = useCallback(async () => {
    try {
      setSessions(await listSessions());
      setHistoryError(null);
    } catch (caught) {
      setHistoryError(caught instanceof ApiError ? caught.message : "Chat history could not be loaded.");
    }
  }, []);

  const changeHistory = useCallback(
    async (action: () => Promise<void>) => {
      try {
        await action();
      } catch (caught) {
        setHistoryError(caught instanceof ApiError ? caught.message : "The change could not be saved.");
        return;
      }
      await refreshSessions();
    },
    [refreshSessions],
  );

  useEffect(() => {
    void refreshSessions();
  }, [refreshSessions]);

  useEffect(() => {
    const controller = new AbortController();
    listModels(controller.signal)
      .then((loaded) => {
        setModels(loaded);
        setModelId((current) => current ?? (loaded.find((m) => m.model_id === DEFAULT_MODEL) ?? loaded[0])?.model_id ?? null);
      })
      .catch((caught) => {
        if (!isAbort(caught)) setModelError(caught instanceof ApiError ? caught.message : "Could not load models.");
      });
    return () => controller.abort();
  }, []);

  // Runs that can answer questions are the ones with a deployed pattern.
  useEffect(() => {
    if (mode !== "rag" || view !== "chat") return;
    let cancelled = false;
    listRuns()
      .then((runs) => {
        if (cancelled) return;
        const ready = runs.filter((run) => run.deployed);
        setRagRuns(ready);
        setRagRunId((current) => (ready.some((run) => run.id === current) ? current : (ready[0]?.id ?? null)));
        setRagError(null);
      })
      .catch((caught) => {
        if (!cancelled) setRagError(caught instanceof ApiError ? caught.message : "Could not load the runs.");
      });
    return () => {
      cancelled = true;
    };
  }, [mode, view]);

  const selectedModel = models.find((m) => m.model_id === modelId) ?? null;
  const selectedRun = ragRuns.find((run) => run.id === ragRunId) ?? null;

  return (
    <Theme theme={theme} className="app">
      <Header aria-label="watsonx.ai chat">
        <HeaderName href="#" prefix="IBM">
          watsonx.ai chat
        </HeaderName>
        <HeaderGlobalBar>
          <HeaderGlobalAction aria-label="Settings" tooltipAlignment="end" onClick={() => setSettingsOpen(true)}>
            <Settings size={20} />
          </HeaderGlobalAction>
          <HeaderGlobalAction
            aria-label={theme === "g10" ? "Switch to dark theme" : "Switch to light theme"}
            tooltipAlignment="end"
            onClick={() => setTheme(theme === "g10" ? "g100" : "g10")}
          >
            {theme === "g10" ? <Asleep size={20} /> : <Light size={20} />}
          </HeaderGlobalAction>
        </HeaderGlobalBar>
      </Header>

      <div className="app__body">
        <Sidebar
          sessions={sessions}
          activeId={activeId}
          view={view}
          onSelect={(id) => {
            const picked = sessions.find((session) => session.id === id);
            if (picked) setMode(picked.mode);
            setActiveId(id);
            setView("chat");
          }}
          onNew={() => {
            setActiveId(null);
            setView("chat");
          }}
          onRename={(id, title) => changeHistory(() => renameSession(id, title))}
          onDelete={(id) =>
            changeHistory(async () => {
              await deleteSession(id);
              if (id === activeId) setActiveId(null);
            })
          }
          onOpenKb={() => setView("kb")}
        />

        <main className="main">
          {view === "kb" ? (
            <KnowledgeBaseView />
          ) : (
            <>
              <div className="main__header">
                {mode === "chat" ? (
                  <Dropdown
                    id="model-picker"
                    titleText="Model"
                    label={modelError ? "Models unavailable" : "Select a model"}
                    size="sm"
                    items={models}
                    itemToString={(item: ModelInfo | null) => (item ? item.label : "")}
                    selectedItem={selectedModel}
                    disabled={models.length === 0}
                    onChange={({ selectedItem }: { selectedItem: ModelInfo | null }) =>
                      setModelId(selectedItem ? selectedItem.model_id : null)
                    }
                  />
                ) : (
                  <Dropdown
                    id="run-picker"
                    titleText="Knowledge base run"
                    label={ragRuns.length === 0 ? "No run is ready" : "Select a run"}
                    size="sm"
                    items={ragRuns}
                    itemToString={(item: RunSummary | null) => (item ? (item.name ?? item.id) : "")}
                    selectedItem={selectedRun}
                    disabled={ragRuns.length === 0}
                    onChange={({ selectedItem }: { selectedItem: RunSummary | null }) => setRagRunId(selectedItem ? selectedItem.id : null)}
                  />
                )}
                <ContentSwitcher
                  size="sm"
                  selectedIndex={mode === "chat" ? 0 : 1}
                  onChange={(event: { name?: string | number }) => {
                    const next: ChatMode = event.name === "rag" ? "rag" : "chat";
                    if (next === mode) return;
                    // A chat belongs to one mode, so switching starts a new chat.
                    setActiveId(null);
                    setMode(next);
                  }}
                >
                  <Switch name="chat" text="General chat" />
                  <Switch name="rag" text="Chat with my docs" />
                </ContentSwitcher>
              </div>
              {mode === "rag" && ragError && (
                <InlineNotification kind="error" title="Runs could not be loaded." subtitle={ragError} lowContrast hideCloseButton />
              )}
              {mode === "rag" && !ragError && ragRuns.length === 0 && (
                <InlineNotification
                  kind="info"
                  title="No knowledge base is ready."
                  subtitle="Open the knowledge base, upload documents and a benchmark, and start a run. Once it finishes you can chat with your documents here."
                  lowContrast
                  hideCloseButton
                />
              )}
              {modelError && (
                <InlineNotification kind="error" title="Models could not be loaded." subtitle={modelError} lowContrast hideCloseButton />
              )}
              {historyError && (
                <InlineNotification kind="error" title="Chat history problem." subtitle={historyError} lowContrast hideCloseButton />
              )}
              <ChatView
                sessionId={activeId}
                mode={mode}
                modelId={modelId}
                ragRunId={ragRunId}
                supportsImages={selectedModel?.supports_images ?? false}
                temperature={settings.temperature}
                maxTokens={settings.maxTokens}
                onSessionCreated={(session) => setActiveId(session.id)}
                onTurnSaved={() => void refreshSessions()}
              />
            </>
          )}
        </main>
      </div>

      <SettingsModal open={settingsOpen} settings={settings} onChange={setSettings} onClose={() => setSettingsOpen(false)} />
    </Theme>
  );
}
