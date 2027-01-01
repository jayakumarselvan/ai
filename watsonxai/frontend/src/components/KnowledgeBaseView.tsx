import { TrashCan } from "@carbon/icons-react";
import {
  Button,
  FileUploaderButton,
  IconButton,
  InlineLoading,
  InlineNotification,
  Modal,
  Select,
  SelectItem,
  Tag,
  TextInput,
  Tile,
} from "@carbon/react";
import { useCallback, useEffect, useState } from "react";

import { ApiError } from "../api/client";
import {
  checkKbFile,
  deleteKbFile,
  deleteRun,
  getRun,
  isActive,
  KB_EXTENSIONS,
  listKbFiles,
  listRuns,
  startRun,
  uploadKbFile,
  type KbFiles,
  type RunDetail,
  type RunMetric,
  type RunSummary,
} from "../api/kb";

const POLL_MS = 10_000;
const TAG_TYPE: Record<string, "blue" | "green" | "red" | "gray"> = {
  queued: "gray",
  pending: "gray",
  running: "blue",
  completed: "green",
  failed: "red",
  canceled: "gray",
};

type Confirm = { kind: "start" } | { kind: "delete"; run: RunSummary } | null;

const message = (caught: unknown, fallback: string) => (caught instanceof ApiError ? caught.message : fallback);

export default function KnowledgeBaseView() {
  const [files, setFiles] = useState<KbFiles>({ documents: [], benchmark: null });
  const [runs, setRuns] = useState<RunSummary[]>([]);
  const [openId, setOpenId] = useState<string | null>(null);
  const [detail, setDetail] = useState<RunDetail | null>(null);
  const [name, setName] = useState("");
  const [metric, setMetric] = useState<RunMetric>("faithfulness");
  const [confirm, setConfirm] = useState<Confirm>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const refresh = useCallback(async () => {
    try {
      const [loadedFiles, loadedRuns] = await Promise.all([listKbFiles(), listRuns()]);
      setFiles(loadedFiles);
      setRuns(loadedRuns);
    } catch (caught) {
      setError(message(caught, "The knowledge base could not be loaded."));
    }
  }, []);

  useEffect(() => {
    void refresh();
  }, [refresh]);

  // Runs take minutes to hours. Poll the list, and the open run's details, while any run is active.
  const anyActive = runs.some(isActive);
  useEffect(() => {
    if (!anyActive) return;
    const timer = setInterval(() => void refresh(), POLL_MS);
    return () => clearInterval(timer);
  }, [anyActive, refresh]);

  useEffect(() => {
    if (!openId) return;
    let cancelled = false;
    getRun(openId)
      .then((loaded) => {
        if (!cancelled) setDetail(loaded);
      })
      .catch((caught) => {
        if (!cancelled) setError(message(caught, "The run could not be loaded."));
      });
    return () => {
      cancelled = true;
    };
  }, [openId, runs]);

  const act = async (action: () => Promise<void>, failure: string) => {
    setBusy(true);
    setError(null);
    try {
      await action();
      await refresh();
    } catch (caught) {
      setError(message(caught, failure));
    } finally {
      setBusy(false);
    }
  };

  const upload = (kind: "document" | "benchmark", list: FileList | null) => {
    const file = list?.[0];
    if (!file) return;
    const problem = checkKbFile(kind, file);
    if (problem) {
      setError(problem);
      return;
    }
    void act(async () => void (await uploadKbFile(kind, file)), "The file could not be uploaded.");
  };

  const ready = files.documents.length > 0 && files.benchmark !== null && name.trim() !== "";

  const submitConfirm = () => {
    const current = confirm;
    setConfirm(null);
    if (current?.kind === "start") {
      void act(async () => {
        await startRun(name.trim(), metric);
        setName("");
      }, "The run could not be started.");
    } else if (current?.kind === "delete") {
      void act(async () => {
        await deleteRun(current.run.id);
        if (openId === current.run.id) setOpenId(null);
      }, "The run could not be removed.");
    }
  };

  return (
    <section className="kb-view" aria-labelledby="kb-heading">
      <h1 id="kb-heading" className="kb-view__heading">
        Knowledge base
      </h1>

      {error && <InlineNotification kind="error" title="Problem." subtitle={error} lowContrast onCloseButtonClick={() => setError(null)} />}

      <Tile className="kb-view__section">
        <h2>Documents</h2>
        <p>PDF, HTML, DOCX, MD, TXT or PPTX files, up to 20 files of 20 MB each.</p>
        <ul className="kb-view__list" aria-label="Documents">
          {files.documents.map((doc) => (
            <li key={doc.name}>
              <span>{doc.name}</span>
              <IconButton label={`Remove ${doc.name}`} kind="ghost" size="sm" disabled={busy} onClick={() => void act(() => deleteKbFile("document", doc.name), "The file could not be removed.")}>
                <TrashCan />
              </IconButton>
            </li>
          ))}
          {files.documents.length === 0 && <li>No documents yet.</li>}
        </ul>
        <FileUploaderButton
          labelText="Add a document"
          buttonKind="tertiary"
          size="md"
          accept={KB_EXTENSIONS}
          disableLabelChanges
          disabled={busy}
          onChange={(event: React.ChangeEvent<HTMLInputElement>) => {
            upload("document", event.target.files);
            event.target.value = "";
          }}
        />
      </Tile>

      <Tile className="kb-view__section">
        <h2>Benchmark</h2>
        <p>
          A JSON list of questions with the expected answer and the files it comes from. AutoAI uses it to score each pattern. Each item needs{" "}
          <code>question</code>, <code>correct_answer</code> and <code>correct_answer_document_ids</code> (file names).
        </p>
        <ul className="kb-view__list" aria-label="Benchmark">
          {files.benchmark ? (
            <li>
              <span>{files.benchmark.name}</span>
              <IconButton label="Remove the benchmark" kind="ghost" size="sm" disabled={busy} onClick={() => void act(() => deleteKbFile("benchmark", "benchmark.json"), "The file could not be removed.")}>
                <TrashCan />
              </IconButton>
            </li>
          ) : (
            <li>No benchmark yet.</li>
          )}
        </ul>
        <FileUploaderButton
          labelText={files.benchmark ? "Replace the benchmark" : "Add the benchmark"}
          buttonKind="tertiary"
          size="md"
          accept={[".json"]}
          disableLabelChanges
          disabled={busy}
          onChange={(event: React.ChangeEvent<HTMLInputElement>) => {
            upload("benchmark", event.target.files);
            event.target.value = "";
          }}
        />
      </Tile>

      <Tile className="kb-view__section">
        <h2>Start a run</h2>
        <p>An AutoAI RAG run tries up to 4 RAG patterns on your documents, scores them with the benchmark, and deploys the best one.</p>
        <TextInput id="run-name" labelText="Run name" value={name} maxLength={100} onChange={(event: React.ChangeEvent<HTMLInputElement>) => setName(event.target.value)} />
        <Select id="run-metric" labelText="Optimize for" value={metric} onChange={(event: React.ChangeEvent<HTMLSelectElement>) => setMetric(event.target.value as RunMetric)}>
          <SelectItem value="faithfulness" text="Faithfulness (answers stick to the documents)" />
          <SelectItem value="answer_correctness" text="Answer correctness (answers match the benchmark)" />
        </Select>
        <Button kind="primary" disabled={!ready || busy} onClick={() => setConfirm({ kind: "start" })}>
          Start run
        </Button>
      </Tile>

      <Tile className="kb-view__section">
        <div className="kb-view__row">
          <h2>Runs</h2>
          <Button kind="ghost" size="sm" disabled={busy} onClick={() => void refresh()}>
            Refresh
          </Button>
        </div>
        {runs.length === 0 && <p>No runs yet.</p>}
        <ul className="kb-view__list" aria-label="Runs">
          {runs.map((run) => (
            <li key={run.id} className="kb-view__run">
              <div className="kb-view__row">
                <span>{run.name ?? run.id}</span>
                <Tag type={TAG_TYPE[run.state ?? ""] ?? "gray"}>{run.state ?? "unknown"}</Tag>
                {run.deployed && <Tag type="green">Ready to chat</Tag>}
                <Button kind="ghost" size="sm" onClick={() => setOpenId(openId === run.id ? null : run.id)}>
                  {openId === run.id ? "Hide results" : "Show results"}
                </Button>
                <IconButton label={isActive(run) ? "Cancel the run" : "Delete the run"} kind="ghost" size="sm" disabled={busy} onClick={() => setConfirm({ kind: "delete", run })}>
                  <TrashCan />
                </IconButton>
              </div>
              {openId === run.id &&
                (detail && detail.id === run.id ? (
                  <div>
                    {detail.step && isActive(detail) && <p>Current step: {detail.step}</p>}
                    {detail.state === "failed" && <p>The run failed: {detail.failure ?? "watsonx.ai gave no reason."}</p>}
                    {detail.patterns.length === 0 ? (
                      <p>{detail.state === "failed" ? "No results." : "No results yet."}</p>
                    ) : (
                      <table className="kb-view__table">
                        <thead>
                          <tr>
                            <th scope="col">Pattern</th>
                            <th scope="col">Scores</th>
                          </tr>
                        </thead>
                        <tbody>
                          {detail.patterns.map((pattern, index) => (
                            <tr key={pattern.name ?? index}>
                              <td>
                                {pattern.name}
                                {pattern.deployed ? " (deployed)" : ""}
                              </td>
                              <td>
                                {Object.entries(pattern.metrics)
                                  .map(([metricName, value]) => `${metricName}: ${value.toFixed(2)}`)
                                  .join(", ")}
                              </td>
                            </tr>
                          ))}
                        </tbody>
                      </table>
                    )}
                  </div>
                ) : (
                  <InlineLoading description="Loading…" />
                ))}
            </li>
          ))}
        </ul>
      </Tile>

      <Modal
        open={confirm !== null}
        modalHeading={confirm?.kind === "start" ? "Start a billed run?" : "Remove this run?"}
        primaryButtonText={confirm?.kind === "start" ? "Start billed run" : "Remove"}
        secondaryButtonText="Cancel"
        danger={confirm?.kind === "delete"}
        onRequestClose={() => setConfirm(null)}
        onRequestSubmit={submitConfirm}
      >
        {confirm?.kind === "start" ? (
          <p>
            AutoAI RAG runs are billed by watsonx.ai: capacity unit hours for the run, plus resource units per 1,000 tokens used by the models.
            The run builds up to 4 patterns and deploys the best one.
          </p>
        ) : (
          <p>This cancels the run if it is still going, and deletes its deployment and results.</p>
        )}
      </Modal>
    </section>
  );
}
