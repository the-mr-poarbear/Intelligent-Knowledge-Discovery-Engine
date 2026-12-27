import { useCallback, useEffect, useState } from "react";
import { open } from "@tauri-apps/plugin-dialog";
import {
  Check,
  Copy,
  Download,
  FolderPlus,
  Loader2,
  Play,
  Plus,
  Square,
  Trash2,
} from "lucide-react";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { ipc } from "@/lib/ipc";
import { formatBytes } from "@/lib/utils";
import type {
  EvalDataset,
  EvalDownloadProgress,
  EvalMode,
  EvalQueryEntry,
  EvalQueryResult,
  EvalRelevanceMode,
  EvalRun,
  IndexedDocumentItem,
} from "@/types/ipc";

interface EvaluationPanelProps {
  isTauri: boolean;
  evalProgress: EvalDownloadProgress | null;
  onDataChanged: () => void;
}

const EVAL_MODE_OPTIONS: Array<{ id: EvalMode; label: string }> = [
  { id: "keyword", label: "BM25" },
  { id: "dense", label: "Dense" },
  { id: "hybrid", label: "Hybrid RRF" },
  { id: "hybrid_rerank", label: "Hybrid + Rerank" },
];

export function EvaluationPanel({ isTauri, evalProgress, onDataChanged }: EvaluationPanelProps) {
  const [datasets, setDatasets] = useState<EvalDataset[]>([]);
  const [selectedDatasetId, setSelectedDatasetId] = useState<string>("");
  const [datasetQueries, setDatasetQueries] = useState<EvalQueryEntry[]>([]);
  const [runs, setRuns] = useState<EvalRun[]>([]);
  const [expandedRunId, setExpandedRunId] = useState<string | null>(null);
  const [runDetails, setRunDetails] = useState<EvalQueryResult[]>([]);
  const [copiedRunId, setCopiedRunId] = useState<string | null>(null);

  const [queryPreset, setQueryPreset] = useState<number>(50);
  const [selectedModes, setSelectedModes] = useState<EvalMode[]>(["keyword", "dense", "hybrid"]);
  const [cutoffK, setCutoffK] = useState<number>(10);
  const [relevanceMode, setRelevanceMode] = useState<EvalRelevanceMode>("strict");
  const [useLengthPenalty, setUseLengthPenalty] = useState<boolean>(true);
  const [labelPrefix, setLabelPrefix] = useState<string>("");

  const [customName, setCustomName] = useState<string>("");
  const [newQueryText, setNewQueryText] = useState<string>("");
  const [availableDocs, setAvailableDocs] = useState<IndexedDocumentItem[]>([]);
  const [pickedDocs, setPickedDocs] = useState<Record<string, number>>({});

  const [running, setRunning] = useState(false);
  const [busyAction, setBusyAction] = useState<string | null>(null);
  const [notice, setNotice] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);

  const isDownloading = evalProgress?.state === "downloading";

  const loadAll = useCallback(async () => {
    if (!isTauri) return;
    try {
      const [dsRes, runsRes] = await Promise.all([ipc.evalListDatasets(), ipc.evalListRuns()]);
      setDatasets(dsRes.datasets);
      setRuns(runsRes.runs);
      setSelectedDatasetId((prev) =>
        prev && dsRes.datasets.some((d) => d.dataset_id === prev)
          ? prev
          : dsRes.datasets[0]?.dataset_id ?? "",
      );
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    }
  }, [isTauri]);

  useEffect(() => {
    void loadAll();
  }, [loadAll]);

  useEffect(() => {
    if (!isTauri || !evalProgress) return;
    if (evalProgress.state === "ready" || evalProgress.state === "completed") {
      setNotice(evalProgress.message ?? "Benchmark ready.");
      void loadAll();
      if (evalProgress.dataset?.dataset_id) {
        setSelectedDatasetId(evalProgress.dataset.dataset_id);
      }
    } else if (evalProgress.state === "error") {
      setError(evalProgress.message ?? "Benchmark download failed.");
    } else if (evalProgress.state === "cancelled") {
      setNotice("Benchmark download cancelled.");
    }
  }, [evalProgress, isTauri, loadAll]);

  const selectedDataset = datasets.find((d) => d.dataset_id === selectedDatasetId) ?? null;

  useEffect(() => {
    if (!isTauri || !selectedDatasetId) {
      setDatasetQueries([]);
      return;
    }
    void ipc
      .evalGetDataset(selectedDatasetId)
      .then((res) => setDatasetQueries(res.queries))
      .catch(() => setDatasetQueries([]));
  }, [isTauri, selectedDatasetId]);

  useEffect(() => {
    if (!isTauri || selectedDataset?.source !== "custom") return;
    void ipc
      .listDocuments({ status: "indexed", limit: 200 })
      .then((res) => setAvailableDocs(res.items))
      .catch(() => setAvailableDocs([]));
  }, [isTauri, selectedDataset?.source]);

  const handleDownloadMiracl = async () => {
    if (!isTauri) return;
    try {
      setError(null);
      setNotice(null);
      const picked = await open({ directory: true, multiple: false });
      if (!picked || typeof picked !== "string") return;
      await ipc.evalDownloadMiracl({ folderPath: picked, maxQueries: queryPreset });
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    }
  };

  const handleImportManifest = async () => {
    if (!isTauri) return;
    try {
      setError(null);
      setNotice(null);
      const picked = await open({ directory: true, multiple: false });
      if (!picked || typeof picked !== "string") return;
      setBusyAction("import");
      const res = await ipc.evalImportManifest(picked);
      setNotice(`Imported ${res.dataset.name}.`);
      await loadAll();
      setSelectedDatasetId(res.dataset.dataset_id);
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setBusyAction(null);
    }
  };

  const handleIndexBenchmarkFolder = async (ds: EvalDataset) => {
    if (!isTauri || !ds.folder_path) return;
    setBusyAction(`index-${ds.dataset_id}`);
    setError(null);
    try {
      if (!ds.folder_id) {
        await ipc.addFolder({
          path: ds.folder_path,
          displayName: ds.name,
        });
      }
      await ipc.startIndexing({ jobType: "incremental" });
      setNotice(`Added "${ds.name}" and started indexing. Run evaluation once indexing finishes.`);
      onDataChanged();
      await loadAll();
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setBusyAction(null);
    }
  };

  const handleCreateCustom = async () => {
    if (!isTauri || !customName.trim()) return;
    setBusyAction("create-custom");
    setError(null);
    try {
      const res = await ipc.evalCreateDataset(customName.trim());
      setCustomName("");
      await loadAll();
      setSelectedDatasetId(res.dataset.dataset_id);
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setBusyAction(null);
    }
  };

  const handleDeleteDataset = async (datasetId: string) => {
    if (!isTauri) return;
    setBusyAction(`del-ds-${datasetId}`);
    setError(null);
    try {
      await ipc.evalDeleteDataset(datasetId);
      if (selectedDatasetId === datasetId) setSelectedDatasetId("");
      await loadAll();
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setBusyAction(null);
    }
  };

  const handleAddCustomQuery = async () => {
    if (!isTauri || !selectedDatasetId || !newQueryText.trim()) return;
    const refs = Object.entries(pickedDocs)
      .filter(([, rel]) => rel > 0)
      .map(([doc_ref, relevance]) => ({ doc_ref, relevance }));
    if (refs.length === 0) {
      setError("Pick at least one relevant document for the query.");
      return;
    }
    setBusyAction("add-query");
    setError(null);
    try {
      await ipc.evalAddQuery({
        datasetId: selectedDatasetId,
        queryText: newQueryText.trim(),
        relevantDocRefs: refs,
      });
      setNewQueryText("");
      setPickedDocs({});
      const detail = await ipc.evalGetDataset(selectedDatasetId);
      setDatasetQueries(detail.queries);
      await loadAll();
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setBusyAction(null);
    }
  };

  const handleDeleteQuery = async (queryId: string) => {
    if (!isTauri || !selectedDatasetId) return;
    try {
      await ipc.evalDeleteQuery(selectedDatasetId, queryId);
      const detail = await ipc.evalGetDataset(selectedDatasetId);
      setDatasetQueries(detail.queries);
      await loadAll();
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    }
  };

  const handleRunComparison = async () => {
    if (!isTauri || !selectedDatasetId || selectedModes.length === 0) return;
    setRunning(true);
    setError(null);
    setNotice(null);
    try {
      const res = await ipc.evalRunComparison({
        datasetId: selectedDatasetId,
        modes: selectedModes,
        k: cutoffK,
        relevanceMode,
        shortChunkPenaltyEnabled: useLengthPenalty,
        labelPrefix: labelPrefix.trim() || undefined,
      });
      setNotice(`Completed ${res.runs.length} evaluation run(s).`);
      await loadAll();
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setRunning(false);
    }
  };

  const handleToggleRunDetails = async (runId: string) => {
    if (expandedRunId === runId) {
      setExpandedRunId(null);
      setRunDetails([]);
      return;
    }
    try {
      const res = await ipc.evalGetRun(runId);
      setExpandedRunId(runId);
      setRunDetails(res.results);
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    }
  };

  const handleCopyRun = async (run: EvalRun) => {
    const text = JSON.stringify(
      {
        label: run.label,
        dataset: run.dataset_name,
        mode: run.mode,
        relevance_mode: run.relevance_mode,
        k: run.k,
        created_at: run.created_at,
        metrics: run.metrics,
        perf: run.perf,
        config: run.config,
      },
      null,
      2,
    );
    try {
      await navigator.clipboard.writeText(text);
      setCopiedRunId(run.run_id);
      window.setTimeout(() => {
        setCopiedRunId((prev) => (prev === run.run_id ? null : prev));
      }, 1800);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to copy to clipboard.");
    }
  };

  const handleDeleteRun = async (runId: string) => {
    if (!isTauri) return;
    try {
      await ipc.evalDeleteRun(runId);
      if (expandedRunId === runId) {
        setExpandedRunId(null);
        setRunDetails([]);
      }
      await loadAll();
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    }
  };

  const toggleMode = (mode: EvalMode) => {
    setSelectedModes((prev) =>
      prev.includes(mode) ? prev.filter((m) => m !== mode) : [...prev, mode],
    );
  };

  return (
    <div className="space-y-4">
      {error && (
        <div className="rounded-lg border border-destructive/30 bg-destructive/10 px-4 py-2.5 text-xs text-foreground">
          {error}
        </div>
      )}
      {notice && (
        <div className="rounded-lg border border-success/30 bg-success/10 px-4 py-2.5 text-xs text-foreground">
          {notice}
        </div>
      )}

      {/* 1. Benchmark Datasets */}
      <Card>
        <CardHeader>
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div>
              <CardTitle>Benchmark Datasets</CardTitle>
              <CardDescription>
                Download a compact MIRACL-fa subset on demand into a folder you pick —
                deterministically split into .txt, .md, .docx, and .pdf files across runs.
              </CardDescription>
            </div>
            <Badge variant="neutral">{datasets.length} saved</Badge>
          </div>
        </CardHeader>
        <CardContent className="space-y-4 text-xs">
          <div className="flex flex-wrap items-center gap-2 rounded-md border border-border bg-muted/30 p-3">
            <label className="flex items-center gap-2 text-muted-foreground">
              Queries:
              <select
                value={queryPreset}
                disabled={isDownloading}
                onChange={(e) => setQueryPreset(Number(e.target.value))}
                className="rounded-md border border-border bg-background px-2 py-1 text-xs text-foreground"
              >
                <option value={25}>25 queries (fastest)</option>
                <option value={50}>50 queries (recommended)</option>
                <option value={100}>100 queries (thorough)</option>
              </select>
            </label>

            {isDownloading ? (
              <Button
                variant="outline"
                size="sm"
                onClick={() => void ipc.evalCancelDownload()}
              >
                <Square className="h-3.5 w-3.5" />
                Cancel download
              </Button>
            ) : (
              <Button
                size="sm"
                disabled={!isTauri}
                onClick={() => void handleDownloadMiracl()}
              >
                <Download className="h-3.5 w-3.5" />
                Download MIRACL-fa…
              </Button>
            )}

            <Button
              variant="outline"
              size="sm"
              disabled={!isTauri || isDownloading || busyAction === "import"}
              onClick={() => void handleImportManifest()}
            >
              {busyAction === "import" && <Loader2 className="h-3.5 w-3.5 animate-spin" />}
              Import manifest folder…
            </Button>

            <div className="ml-auto flex items-center gap-1.5">
              <input
                type="text"
                placeholder="New custom dataset name…"
                value={customName}
                onChange={(e) => setCustomName(e.target.value)}
                onKeyDown={(e) => {
                  if (e.key === "Enter") void handleCreateCustom();
                }}
                className="w-48 rounded-md border border-border bg-background px-2.5 py-1 text-xs text-foreground"
              />
              <Button
                variant="outline"
                size="sm"
                disabled={!isTauri || !customName.trim() || busyAction === "create-custom"}
                onClick={() => void handleCreateCustom()}
              >
                <Plus className="h-3.5 w-3.5" />
                Create
              </Button>
            </div>
          </div>

          {isDownloading && (
            <div className="space-y-1.5 rounded-md border border-border bg-muted/40 px-3 py-2">
              <div className="h-2 w-full overflow-hidden rounded-full bg-muted">
                <div
                  className="h-full bg-primary transition-all duration-200"
                  style={{ width: `${Math.min(100, Math.max(3, evalProgress?.percent ?? 5))}%` }}
                />
              </div>
              <div className="flex items-center justify-between gap-2 text-[11px] text-muted-foreground">
                <span className="truncate">{evalProgress?.message ?? "Preparing download…"}</span>
                {evalProgress?.downloaded_bytes ? (
                  <span className="shrink-0 font-mono">
                    {formatBytes(evalProgress.downloaded_bytes)}
                  </span>
                ) : null}
              </div>
            </div>
          )}

          {datasets.length === 0 ? (
            <div className="rounded-md border border-dashed border-border px-4 py-6 text-center text-muted-foreground">
              No evaluation datasets yet. Download a MIRACL-fa subset or create a custom dataset
              for your own documents.
            </div>
          ) : (
            <div className="divide-y divide-border rounded-md border border-border">
              {datasets.map((ds) => {
                const selected = ds.dataset_id === selectedDatasetId;
                const fmtCounts = ds.metadata?.format_counts;
                return (
                  <div
                    key={ds.dataset_id}
                    onClick={() => setSelectedDatasetId(ds.dataset_id)}
                    role="button"
                    tabIndex={0}
                    onKeyDown={(e) => {
                      if (e.key === "Enter" || e.key === " ") setSelectedDatasetId(ds.dataset_id);
                    }}
                    className={`flex flex-wrap items-center justify-between gap-2 px-3.5 py-2.5 transition-colors ${
                      selected ? "bg-primary/5" : "hover:bg-muted/40"
                    }`}
                  >
                    <div className="min-w-0 space-y-0.5">
                      <div className="flex flex-wrap items-center gap-2">
                        <span className="font-medium text-foreground">{ds.name}</span>
                        <Badge variant="neutral">{ds.source}</Badge>
                        <span className="text-[11px] text-muted-foreground">
                          {ds.query_count} queries · {ds.doc_count} docs · {ds.run_count} runs
                        </span>
                        {fmtCounts && (
                          <span className="font-mono text-[10px] text-muted-foreground">
                            {Object.entries(fmtCounts)
                              .filter(([, n]) => n > 0)
                              .map(([ext, n]) => `${ext}:${n}`)
                              .join(" ")}
                          </span>
                        )}
                      </div>
                      {ds.folder_path && (
                        <div className="truncate font-mono text-[11px] text-muted-foreground">
                          {ds.folder_path}
                        </div>
                      )}
                    </div>
                    <div className="flex shrink-0 items-center gap-1.5">
                      {ds.folder_path && !ds.folder_id && (
                        <Button
                          variant="outline"
                          size="sm"
                          disabled={busyAction === `index-${ds.dataset_id}`}
                          onClick={(e) => {
                            e.stopPropagation();
                            void handleIndexBenchmarkFolder(ds);
                          }}
                        >
                          {busyAction === `index-${ds.dataset_id}` ? (
                            <Loader2 className="h-3.5 w-3.5 animate-spin" />
                          ) : (
                            <FolderPlus className="h-3.5 w-3.5" />
                          )}
                          Add &amp; Index Folder
                        </Button>
                      )}
                      {ds.folder_id && <Badge variant="success">Indexed folder</Badge>}
                      <Button
                        variant="ghost"
                        size="sm"
                        disabled={busyAction === `del-ds-${ds.dataset_id}`}
                        onClick={(e) => {
                          e.stopPropagation();
                          void handleDeleteDataset(ds.dataset_id);
                        }}
                      >
                        <Trash2 className="h-3.5 w-3.5 text-muted-foreground" />
                      </Button>
                    </div>
                  </div>
                );
              })}
            </div>
          )}

          {/* Custom query editor */}
          {selectedDataset?.source === "custom" && (
            <div className="space-y-3 rounded-md border border-border bg-muted/20 p-3">
              <div className="font-medium text-foreground">
                Add labeled query to &ldquo;{selectedDataset.name}&rdquo;
              </div>
              <div className="flex flex-wrap gap-2">
                <input
                  type="text"
                  placeholder="Enter a test query…"
                  dir="auto"
                  value={newQueryText}
                  onChange={(e) => setNewQueryText(e.target.value)}
                  className="min-w-[220px] flex-1 rounded-md border border-border bg-background px-2.5 py-1.5 text-xs text-foreground"
                />
                <Button
                  size="sm"
                  disabled={busyAction === "add-query" || !newQueryText.trim()}
                  onClick={() => void handleAddCustomQuery()}
                >
                  Save query
                </Button>
              </div>
              <div className="max-h-40 space-y-1 overflow-y-auto rounded border border-border bg-background p-2">
                {availableDocs.length === 0 ? (
                  <div className="text-[11px] text-muted-foreground">
                    Index documents first to label them here.
                  </div>
                ) : (
                  availableDocs.map((doc) => {
                    const grade = pickedDocs[doc.document_id] ?? 0;
                    return (
                      <div
                        key={doc.document_id}
                        className="flex items-center justify-between gap-2 text-[11px]"
                      >
                        <span className="truncate font-mono text-foreground">{doc.filename}</span>
                        <select
                          value={grade}
                          onChange={(e) =>
                            setPickedDocs((prev) => ({
                              ...prev,
                              [doc.document_id]: Number(e.target.value),
                            }))
                          }
                          className="rounded border border-border bg-background px-1.5 py-0.5 text-[10px]"
                        >
                          <option value={0}>—</option>
                          <option value={1}>Related (1)</option>
                          <option value={2}>Exact (2)</option>
                        </select>
                      </div>
                    );
                  })
                )}
              </div>
              {datasetQueries.length > 0 && (
                <div className="divide-y divide-border rounded border border-border bg-background">
                  {datasetQueries.map((q) => (
                    <div
                      key={q.query_id}
                      className="flex items-center justify-between gap-2 px-2.5 py-1.5 text-[11px]"
                    >
                      <span dir="auto" className="truncate text-foreground">
                        {q.query_text}{" "}
                        <span className="text-muted-foreground">
                          ({q.positive_count} exact · {q.related_count} related)
                        </span>
                      </span>
                      <button
                        type="button"
                        onClick={() => void handleDeleteQuery(q.query_id)}
                        className="text-muted-foreground hover:text-destructive"
                      >
                        <Trash2 className="h-3 w-3" />
                      </button>
                    </div>
                  ))}
                </div>
              )}
            </div>
          )}
        </CardContent>
      </Card>

      {/* 2. Run Comparison */}
      <Card>
        <CardHeader>
          <CardTitle>Run Comparison</CardTitle>
          <CardDescription>
            Compare retrieval strategies side by side under Strict (QA: exact answers only) or
            Discovery (graded 2/1/0: rewards exact answers higher while counting related docs).
          </CardDescription>
        </CardHeader>
        <CardContent className="space-y-3 text-xs">
          <div className="flex flex-wrap items-center gap-4">
            <div className="flex flex-wrap items-center gap-2.5">
              {EVAL_MODE_OPTIONS.map((opt) => (
                <label key={opt.id} className="flex items-center gap-1.5 text-foreground">
                  <input
                    type="checkbox"
                    checked={selectedModes.includes(opt.id)}
                    onChange={() => toggleMode(opt.id)}
                  />
                  {opt.label}
                </label>
              ))}
            </div>
            <label className="flex items-center gap-1.5 text-muted-foreground">
              K:
              <select
                value={cutoffK}
                onChange={(e) => setCutoffK(Number(e.target.value))}
                className="rounded-md border border-border bg-background px-2 py-1 text-xs text-foreground"
              >
                <option value={5}>5</option>
                <option value={10}>10</option>
                <option value={20}>20</option>
              </select>
            </label>
            <label className="flex items-center gap-1.5 text-muted-foreground">
              Scoring:
              <select
                value={relevanceMode}
                onChange={(e) => setRelevanceMode(e.target.value as EvalRelevanceMode)}
                className="rounded-md border border-border bg-background px-2 py-1 text-xs text-foreground"
              >
                <option value="strict">Strict (exact = 1, neg = 0)</option>
                <option value="discovery">Discovery (exact = 2, rel = 1)</option>
              </select>
            </label>
            <label className="flex items-center gap-1.5 text-foreground">
              <input
                type="checkbox"
                checked={useLengthPenalty}
                onChange={(e) => setUseLengthPenalty(e.target.checked)}
              />
              Short-chunk penalty
            </label>
          </div>

          <div className="flex flex-wrap items-center gap-2">
            <input
              type="text"
              placeholder="Optional run label (e.g. baseline, chunk-400)…"
              value={labelPrefix}
              onChange={(e) => setLabelPrefix(e.target.value)}
              className="w-64 rounded-md border border-border bg-background px-2.5 py-1.5 text-xs text-foreground"
            />
            <Button
              size="sm"
              disabled={!isTauri || !selectedDatasetId || selectedModes.length === 0 || running}
              onClick={() => void handleRunComparison()}
            >
              {running ? (
                <Loader2 className="h-3.5 w-3.5 animate-spin" />
              ) : (
                <Play className="h-3.5 w-3.5" />
              )}
              {running ? "Running benchmark…" : "Run Evaluation"}
            </Button>
          </div>
        </CardContent>
      </Card>

      {/* 3. Results & History */}
      <Card>
        <CardHeader>
          <div className="flex items-center justify-between gap-2">
            <CardTitle>Results &amp; Run History</CardTitle>
            <span className="text-[11px] text-muted-foreground">
              Click a run to inspect per-query hits (weakest first)
            </span>
          </div>
        </CardHeader>
        <CardContent className="space-y-3 text-xs">
          {runs.length === 0 ? (
            <div className="rounded-md border border-dashed border-border px-4 py-6 text-center text-muted-foreground">
              No evaluation runs recorded yet. Headless CLI is also available via{" "}
              <code className="rounded bg-muted px-1 py-0.5">lkde-eval</code>.
            </div>
          ) : (
            <div className="overflow-x-auto rounded-md border border-border">
              <table className="w-full text-left text-[11px]">
                <thead className="border-b border-border bg-muted/50 text-muted-foreground">
                  <tr>
                    <th className="px-3 py-2 font-medium">Run</th>
                    <th className="px-2 py-2 font-medium">Dataset</th>
                    <th className="px-2 py-2 font-medium">Mode</th>
                    <th className="px-2 py-2 text-right font-medium">R@K</th>
                    <th className="px-2 py-2 text-right font-medium">P@K</th>
                    <th className="px-2 py-2 text-right font-medium">MRR</th>
                    <th className="px-2 py-2 text-right font-medium">NDCG@K</th>
                    <th className="px-2 py-2 text-right font-medium">p50 / p95 ms</th>
                    <th className="px-2 py-2 text-right font-medium">RAM</th>
                    <th className="px-2 py-2" />
                  </tr>
                </thead>
                <tbody className="divide-y divide-border">
                  {runs.map((r) => {
                    const expanded = expandedRunId === r.run_id;
                    return (
                      <tr
                        key={r.run_id}
                        onClick={() => void handleToggleRunDetails(r.run_id)}
                        className={`cursor-pointer transition-colors ${
                          expanded ? "bg-primary/5" : "hover:bg-muted/30"
                        }`}
                      >
                        <td className="px-3 py-2 font-medium text-foreground">
                          {r.label}
                          <div className="text-[10px] font-normal text-muted-foreground">
                            @{r.k} · {new Date(r.created_at).toLocaleString()}
                          </div>
                        </td>
                        <td className="px-2 py-2 text-muted-foreground">{r.dataset_name}</td>
                        <td className="px-2 py-2">
                          <Badge variant={r.relevance_mode === "discovery" ? "success" : "neutral"}>
                            {r.relevance_mode}
                          </Badge>
                        </td>
                        <td className="px-2 py-2 text-right font-mono">
                          {r.metrics.recall_at_k.toFixed(4)}
                        </td>
                        <td className="px-2 py-2 text-right font-mono">
                          {r.metrics.precision_at_k.toFixed(4)}
                        </td>
                        <td className="px-2 py-2 text-right font-mono">
                          {r.metrics.mrr.toFixed(4)}
                        </td>
                        <td className="px-2 py-2 text-right font-mono font-semibold text-foreground">
                          {r.metrics.ndcg_at_k.toFixed(4)}
                        </td>
                        <td className="px-2 py-2 text-right font-mono text-muted-foreground">
                          {r.perf.latency_p50_ms.toFixed(1)} / {r.perf.latency_p95_ms.toFixed(1)}
                        </td>
                        <td className="px-2 py-2 text-right font-mono text-muted-foreground">
                          {r.perf.memory_mb.toFixed(0)} MB
                        </td>
                        <td className="px-2 py-2 text-right">
                          <div className="inline-flex items-center gap-2">
                            <button
                              type="button"
                              onClick={(e) => {
                                e.stopPropagation();
                                void handleCopyRun(r);
                              }}
                              className="text-muted-foreground hover:text-foreground"
                              title="Copy run results (JSON)"
                            >
                              {copiedRunId === r.run_id ? (
                                <Check className="h-3.5 w-3.5 text-success" />
                              ) : (
                                <Copy className="h-3.5 w-3.5" />
                              )}
                            </button>
                            <button
                              type="button"
                              onClick={(e) => {
                                e.stopPropagation();
                                void handleDeleteRun(r.run_id);
                              }}
                              className="text-muted-foreground hover:text-destructive"
                              title="Delete run"
                            >
                              <Trash2 className="h-3.5 w-3.5" />
                            </button>
                          </div>
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          )}

          {expandedRunId && runDetails.length > 0 && (() => {
            const expandedRun = runs.find((item) => item.run_id === expandedRunId);
            const isStrict = (expandedRun?.relevance_mode ?? "strict") === "strict";
            return (
              <div className="space-y-2 rounded-md border border-border bg-muted/20 p-3">
                <div className="flex flex-wrap items-center justify-between gap-2 text-[11px]">
                  <span className="font-medium text-foreground">
                    Per-query breakdown (sorted weakest NDCG first)
                  </span>
                  <span className="text-muted-foreground">
                    {isStrict
                      ? "Strict mode: exact = 1 (green), neg = 0 (gray)"
                      : "Discovery mode: exact = 2 (green), related = 1 (yellow)"}
                  </span>
                </div>
                <div className="max-h-64 divide-y divide-border overflow-y-auto rounded border border-border bg-background">
                  {runDetails.map((qr) => (
                    <div key={qr.query_id} className="space-y-1 px-3 py-2 text-[11px]">
                      <div className="flex items-start justify-between gap-2">
                        <span dir="auto" className="font-medium text-foreground">
                          {qr.query_text}
                        </span>
                        <span className="shrink-0 font-mono text-[10px] text-muted-foreground">
                          R:{qr.recall.toFixed(2)} · RR:{qr.rr.toFixed(2)} · NDCG:
                          {qr.ndcg.toFixed(2)} · {qr.latency_ms.toFixed(0)}ms
                        </span>
                      </div>
                      <div className="flex flex-wrap gap-1">
                        {qr.hits.slice(0, 6).map((h, i) => {
                          const effGrade =
                            h.rel >= 2 ? (isStrict ? 1 : 2) : h.rel === 1 ? (isStrict ? 0 : 1) : 0;
                          const badgeVariant =
                            h.rel >= 2 ? "success" : !isStrict && h.rel === 1 ? "warning" : "neutral";
                          const label =
                            h.rel >= 2
                              ? `exact:${effGrade}`
                              : h.rel === 1
                                ? isStrict
                                  ? "neg:0"
                                  : "rel:1"
                                : "0";
                          return (
                            <Badge
                              key={`${h.doc_ref}-${i}`}
                              variant={badgeVariant}
                              className="font-mono text-[9px]"
                              title={
                                h.rel >= 2
                                  ? "Judged positive (exact answer)"
                                  : h.rel === 1
                                    ? isStrict
                                      ? "Judged negative — counts as 0 in Strict mode"
                                      : "Judged related — counts as 1 in Discovery mode"
                                    : "Unjudged document (0)"
                              }
                            >
                              #{i + 1} {h.doc_ref} ({label})
                            </Badge>
                          );
                        })}
                      </div>
                    </div>
                  ))}
                </div>
              </div>
            );
          })()}
        </CardContent>
      </Card>
    </div>
  );
}
