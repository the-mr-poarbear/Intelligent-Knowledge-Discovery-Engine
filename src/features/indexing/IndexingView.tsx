import { useCallback, useEffect, useState } from "react";
import { open } from "@tauri-apps/plugin-dialog";
import {
  AlertTriangle,
  FolderPlus,
  Loader2,
  Pause,
  Play,
  RefreshCw,
  RotateCcw,
  Search,
  Square,
  Trash2,
} from "lucide-react";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { DocumentChunksModal } from "@/features/indexing/DocumentChunksModal";
import { DocumentRowMenu } from "@/features/indexing/DocumentRowMenu";
import { ipc } from "@/lib/ipc";
import type {
  FailedDocument,
  IndexedDocumentItem,
  IndexingProgress,
  TrackedFolder,
} from "@/types/ipc";

interface IndexingViewProps {
  isTauri: boolean;
  progress: IndexingProgress | null;
  modelCached: boolean;
  onOpenSettings: () => void;
  onDataChanged: () => void;
}

const DEFAULT_EXTS = [".pdf", ".docx", ".md", ".markdown", ".txt", ".log", ".csv", ".rst"];
const DEFAULT_EXCLUDES = "**/node_modules/**, **/.git/**, **/__pycache__/**, **/~$*, **/*.tmp, **/*.part";

export function IndexingView({
  isTauri,
  progress,
  modelCached,
  onOpenSettings,
  onDataChanged,
}: IndexingViewProps) {
  const [tab, setTab] = useState<"manage" | "files">("manage");
  const [folders, setFolders] = useState<TrackedFolder[]>([]);
  const [supportedExts, setSupportedExts] = useState<string[]>(DEFAULT_EXTS);
  const [failed, setFailed] = useState<FailedDocument[]>([]);
  const [failedTotal, setFailedTotal] = useState(0);
  const [selectedExts, setSelectedExts] = useState<string[]>([".pdf", ".docx", ".md", ".txt"]);
  const [excludeText, setExcludeText] = useState(DEFAULT_EXCLUDES);
  const [chunkSize, setChunkSize] = useState(600);
  const [chunkOverlap, setChunkOverlap] = useState(120);
  const [maxFileMb, setMaxFileMb] = useState(100);
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);

  const [allDocs, setAllDocs] = useState<IndexedDocumentItem[]>([]);
  const [allDocsTotal, setAllDocsTotal] = useState(0);
  const [docSearch, setDocSearch] = useState("");
  const [docStatusFilter, setDocStatusFilter] = useState("all");
  const [docFolderFilter, setDocFolderFilter] = useState("");
  const [chunksDoc, setChunksDoc] = useState<IndexedDocumentItem | null>(null);
  const [actionNotice, setActionNotice] = useState<string | null>(null);
  const [removingFolderId, setRemovingFolderId] = useState<string | null>(null);
  const [togglingFolderId, setTogglingFolderId] = useState<string | null>(null);
  const [startingKey, setStartingKey] = useState<string | null>(null);
  const [retryingKey, setRetryingKey] = useState<string | null>(null);
  const [reindexingExcluded, setReindexingExcluded] = useState(false);

  const loadDocuments = useCallback(async () => {
    if (!isTauri) return;
    try {
      const res = await ipc.listDocuments({
        folderId: docFolderFilter || undefined,
        status: docStatusFilter === "all" ? undefined : docStatusFilter,
        search: docSearch.trim() || undefined,
        limit: 300,
      });
      setAllDocs(res.items);
      setAllDocsTotal(res.total);
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    }
  }, [isTauri, docFolderFilter, docStatusFilter, docSearch]);

  useEffect(() => {
    if (tab === "files") {
      void loadDocuments();
    }
  }, [tab, loadDocuments, progress?.status]);

  const loadData = useCallback(async () => {
    if (!isTauri) return;
    try {
      const [folderRes, failedRes] = await Promise.all([ipc.listFolders(), ipc.listFailed(100, 0)]);
      setFolders(folderRes.folders);
      if (folderRes.supported_extensions.length > 0) {
        setSupportedExts(folderRes.supported_extensions);
      }
      setFailed(failedRes.items);
      setFailedTotal(failedRes.total);
      setError(null);
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    }
  }, [isTauri]);

  useEffect(() => {
    void loadData();
  }, [loadData, progress?.status]);

  const isRunning = progress?.status === "running";
  const isPaused = progress?.status === "paused";
  const isActive = isRunning || isPaused;

  const pct =
    progress && progress.total > 0
      ? Math.min(100, Math.round((progress.processed / progress.total) * 100))
      : 0;

  const handleAddFolder = async () => {
    if (!isTauri) return;
    try {
      const picked = await open({ directory: true, multiple: false });
      if (!picked || typeof picked !== "string") return;
      if (selectedExts.length === 0) {
        setError("Select at least one file extension before adding a folder.");
        return;
      }
      setBusy(true);
      const excludeGlobs = excludeText
        .split(/[,\n]/)
        .map((g) => g.trim())
        .filter(Boolean);
      await ipc.addFolder({
        path: picked,
        extensions: selectedExts,
        excludeGlobs,
        options: {
          chunk_size: chunkSize,
          chunk_overlap: chunkOverlap,
          max_file_size_mb: maxFileMb,
        },
      });
      await loadData();
      onDataChanged();
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setBusy(false);
    }
  };

  const handleToggleExt = (ext: string) => {
    setSelectedExts((prev) =>
      prev.includes(ext) ? prev.filter((item) => item !== ext) : [...prev, ext],
    );
  };

  const handleToggleFolderEnabled = async (folder: TrackedFolder) => {
    setTogglingFolderId(folder.folder_id);
    try {
      await ipc.updateFolder({ folderId: folder.folder_id, isEnabled: !folder.is_enabled });
      await loadData();
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setTogglingFolderId(null);
    }
  };

  const handleRemoveFolder = async (folderId: string) => {
    setRemovingFolderId(folderId);
    setError(null);
    try {
      await ipc.removeFolder(folderId);
      setActionNotice("Folder removed and associated vectors deleted.");
      await loadData();
      onDataChanged();
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setRemovingFolderId(null);
    }
  };

  const handleStart = async (jobType: "incremental" | "full_scan", folderId?: string) => {
    const key = folderId ?? jobType;
    setStartingKey(key);
    try {
      setError(null);
      await ipc.startIndexing({ jobType, folderId });
      await loadData();
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setStartingKey(null);
    }
  };

  const handleRetry = async (documentIds?: string[]) => {
    const key = documentIds?.length === 1 ? documentIds[0] : "all";
    setRetryingKey(key);
    try {
      setError(null);
      await ipc.retryFailed(documentIds);
      await loadData();
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setRetryingKey(null);
    }
  };

  const handleReindexExcluded = async () => {
    setReindexingExcluded(true);
    setError(null);
    try {
      const res = await ipc.reindexExcluded();
      setActionNotice(
        res.queued > 0
          ? `Re-indexing ${res.queued} excluded file(s)…`
          : "No manually excluded files to re-index.",
      );
      await loadDocuments();
      onDataChanged();
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setReindexingExcluded(false);
    }
  };

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-start justify-between gap-4">
        <div>
          <h1 className="text-xl font-semibold tracking-tight text-foreground">Indexing</h1>
          <p className="mt-1 text-sm text-muted-foreground">
            Manage tracked folders, configure parsing & chunking, and monitor indexing jobs.
          </p>
        </div>
        <div className="flex flex-wrap items-center gap-2">
          <div className="inline-flex rounded-md border border-border bg-muted p-0.5">
            <button
              type="button"
              onClick={() => setTab("manage")}
              className={`rounded px-3 py-1 text-xs font-medium transition-colors ${
                tab === "manage"
                  ? "bg-card text-foreground shadow-xs"
                  : "text-muted-foreground hover:text-foreground"
              }`}
            >
              Folders &amp; Jobs
            </button>
            <button
              type="button"
              onClick={() => setTab("files")}
              className={`rounded px-3 py-1 text-xs font-medium transition-colors ${
                tab === "files"
                  ? "bg-card text-foreground shadow-xs"
                  : "text-muted-foreground hover:text-foreground"
              }`}
            >
              Indexed Files
            </button>
          </div>
          {!isActive ? (
            <>
              <Button
                variant="outline"
                size="sm"
                disabled={!isTauri || folders.length === 0}
                onClick={() => void handleStart("full_scan")}
              >
                <RefreshCw className="h-3.5 w-3.5" />
                Full rescan
              </Button>
              <Button
                size="sm"
                disabled={!isTauri || folders.length === 0}
                onClick={() => void handleStart("incremental")}
              >
                <Play className="h-3.5 w-3.5" />
                Index now
              </Button>
            </>
          ) : (
            <>
              {isRunning ? (
                <Button
                  variant="outline"
                  size="sm"
                  onClick={() => void ipc.pauseIndexing().catch((e) => setError(String(e)))}
                >
                  <Pause className="h-3.5 w-3.5" />
                  Pause
                </Button>
              ) : (
                <Button
                  size="sm"
                  onClick={() => void ipc.resumeIndexing().catch((e) => setError(String(e)))}
                >
                  <Play className="h-3.5 w-3.5" />
                  Resume
                </Button>
              )}
              <Button
                variant="outline"
                size="sm"
                onClick={() => void ipc.cancelIndexing().catch((e) => setError(String(e)))}
              >
                <Square className="h-3.5 w-3.5" />
                Cancel
              </Button>
            </>
          )}
          <Button variant="outline" size="sm" disabled={!isTauri || busy} onClick={() => void handleAddFolder()}>
            <FolderPlus className="h-3.5 w-3.5" />
            Add folder
          </Button>
        </div>
      </div>

      {!isTauri && (
        <div className="rounded-lg border border-warning/30 bg-warning/10 px-4 py-3 text-sm text-foreground">
          Native folder picker and indexing IPC require running inside Tauri (
          <code className="rounded bg-muted px-1.5 py-0.5 text-xs">npm run tauri dev</code>).
        </div>
      )}

      {isTauri && !modelCached && (
        <div className="flex flex-wrap items-center justify-between gap-3 rounded-lg border border-border bg-card px-4 py-3 text-xs">
          <div className="min-w-0">
            <div className="font-medium text-foreground">BGE-M3 embedding model not cached locally</div>
            <div className="mt-0.5 text-muted-foreground">
              Documents still index into SQLite &amp; FTS5 now. Download BGE-M3 or select a local
              model folder in Settings to generate Qdrant vectors (then run Rebuild Vector Index).
            </div>
          </div>
          <Button variant="outline" size="sm" onClick={onOpenSettings}>
            Configure model
          </Button>
        </div>
      )}

      {error && (
        <div className="rounded-lg border border-destructive/30 bg-destructive/10 px-4 py-3 text-sm text-foreground">
          {error}
        </div>
      )}

      {actionNotice && (
        <div className="rounded-lg border border-success/30 bg-success/10 px-4 py-2.5 text-xs text-foreground">
          {actionNotice}
        </div>
      )}

      {tab === "files" ? (
        <Card>
          <CardHeader>
            <div className="flex flex-wrap items-center justify-between gap-3">
              <div>
                <CardTitle>Indexed Files ({allDocsTotal})</CardTitle>
                <CardDescription>
                  Every tracked file with its extraction status, chunk count, and embedding state.
                </CardDescription>
              </div>
              <div className="flex items-center gap-2">
                <Button
                  variant="outline"
                  size="sm"
                  disabled={!isTauri || isActive || reindexingExcluded}
                  onClick={() => void handleReindexExcluded()}
                >
                  {reindexingExcluded ? (
                    <Loader2 className="h-3.5 w-3.5 animate-spin" />
                  ) : (
                    <RotateCcw className="h-3.5 w-3.5" />
                  )}
                  Re-index excluded
                </Button>
                <Button variant="outline" size="sm" disabled={!isTauri} onClick={() => void loadDocuments()}>
                  <RefreshCw className="h-3.5 w-3.5" />
                  Refresh
                </Button>
              </div>
            </div>
          </CardHeader>
          <CardContent className="space-y-3">
            <div className="flex flex-wrap items-center gap-2">
              <div className="flex min-w-[200px] flex-1 items-center gap-2 rounded-md border border-border bg-background px-2.5 py-1.5 text-xs">
                <Search className="h-3.5 w-3.5 text-muted-foreground" />
                <input
                  type="text"
                  dir="auto"
                  value={docSearch}
                  onChange={(e) => setDocSearch(e.target.value)}
                  placeholder="Filter by filename or path…"
                  className="w-full bg-transparent text-xs text-foreground placeholder:text-muted-foreground focus:outline-none"
                />
              </div>
              <select
                value={docStatusFilter}
                onChange={(e) => setDocStatusFilter(e.target.value)}
                className="rounded-md border border-border bg-background px-2.5 py-1.5 text-xs text-foreground"
              >
                <option value="all">All statuses</option>
                <option value="indexed">indexed</option>
                <option value="empty_text">empty_text (no text)</option>
                <option value="failed">failed</option>
                <option value="pending">pending</option>
                <option value="excluded">excluded</option>
                <option value="deleted">deleted</option>
              </select>
              <select
                value={docFolderFilter}
                onChange={(e) => setDocFolderFilter(e.target.value)}
                className="rounded-md border border-border bg-background px-2.5 py-1.5 text-xs text-foreground"
              >
                <option value="">All folders</option>
                {folders.map((f) => (
                  <option key={f.folder_id} value={f.folder_id}>
                    {f.display_name}
                  </option>
                ))}
              </select>
            </div>

            {allDocs.length === 0 ? (
              <div className="rounded-md border border-dashed border-border px-4 py-8 text-center text-xs text-muted-foreground">
                No documents match the current filter.
              </div>
            ) : (
              <div className="divide-y divide-border rounded-md border border-border">
                {allDocs.map((doc) => (
                  <div
                    key={doc.document_id}
                    className="flex flex-wrap items-center justify-between gap-3 px-3.5 py-2.5 text-xs"
                  >
                    <div className="min-w-0 flex-1">
                      <div className="flex flex-wrap items-center gap-2">
                        <span className="truncate font-medium text-foreground" dir="auto">
                          {doc.filename}
                        </span>
                        <Badge
                          variant={
                            doc.status === "indexed"
                              ? "success"
                              : doc.status === "failed"
                                ? "destructive"
                                : doc.status === "empty_text"
                                  ? "warning"
                                  : "neutral"
                          }
                        >
                          {doc.status}
                        </Badge>
                        {doc.status === "indexed" && (
                          <Badge variant={doc.embedding_profile ? "success" : "warning"}>
                            {doc.embedding_profile ? "embedded" : "not embedded"}
                          </Badge>
                        )}
                      </div>
                      <div className="mt-0.5 truncate font-mono text-[11px] text-muted-foreground" title={doc.path}>
                        {doc.path}
                      </div>
                      <div className="mt-0.5 flex flex-wrap items-center gap-x-3 text-[11px] text-muted-foreground">
                        <span>{doc.chunk_count} chunk{doc.chunk_count === 1 ? "" : "s"}</span>
                        {doc.page_count !== null && <span>{doc.page_count} pages</span>}
                        {doc.error_message && <span className="text-destructive">{doc.error_message}</span>}
                      </div>
                    </div>
                    <DocumentRowMenu
                      doc={doc}
                      isBusy={isActive}
                      onOpen={() => void ipc.openDocument(doc.path).catch((e) => setError(String(e)))}
                      onReveal={() => void ipc.revealPath(doc.path).catch((e) => setError(String(e)))}
                      onCopyPath={() => {
                        void navigator.clipboard.writeText(doc.path).then(
                          () => {
                            setActionNotice(`Copied path: ${doc.filename}`);
                            setTimeout(() => setActionNotice(null), 2000);
                          },
                          () => setError("Failed to copy path to clipboard."),
                        );
                      }}
                      onViewChunks={() => setChunksDoc(doc)}
                      onReindex={() => {
                        setError(null);
                        void ipc
                          .reindexDocument(doc.document_id, false)
                          .then(() => {
                            setActionNotice(`Re-indexing ${doc.filename}…`);
                            void loadDocuments();
                            onDataChanged();
                          })
                          .catch((e) => setError(String(e)));
                      }}
                      onReembed={() => {
                        setError(null);
                        void ipc
                          .reembedDocument(doc.document_id)
                          .then(() => {
                            setActionNotice(`Re-embedding ${doc.filename}…`);
                            void loadDocuments();
                            onDataChanged();
                          })
                          .catch((e) => setError(String(e)));
                      }}
                      onForceIndex={() => {
                        setError(null);
                        void ipc
                          .reindexDocument(doc.document_id, true)
                          .then(() => {
                            setActionNotice(`Force-indexing ${doc.filename} (encoding check bypassed)…`);
                            void loadDocuments();
                            onDataChanged();
                          })
                          .catch((e) => setError(String(e)));
                      }}
                      onUnindex={() => {
                        setError(null);
                        void ipc
                          .unindexDocument(doc.document_id)
                          .then(() => {
                            setActionNotice(`Unindexed ${doc.filename}. Future scans will keep it excluded.`);
                            void loadDocuments();
                            onDataChanged();
                          })
                          .catch((e) => setError(String(e)));
                      }}
                    />
                  </div>
                ))}
              </div>
            )}
          </CardContent>
        </Card>
      ) : (
        <>
      {/* Progress card */}
      <Card>
        <CardHeader>
          <div className="flex items-center justify-between gap-2">
            <CardTitle>Indexing Progress</CardTitle>
            <Badge
              variant={
                isRunning
                  ? "warning"
                  : progress?.status === "completed"
                    ? "success"
                    : progress?.status === "failed"
                      ? "destructive"
                      : "neutral"
              }
            >
              {progress?.status ?? "idle"}
            </Badge>
          </div>
          <CardDescription>
            {progress?.current_file
              ? `${progress.current_stage ?? "processing"} · ${progress.current_file}`
              : "Content-hashed incremental pipeline with atomic versioned SQLite + FTS5 commits."}
          </CardDescription>
        </CardHeader>
        <CardContent className="space-y-3">
          <div className="h-2 w-full overflow-hidden rounded-full bg-muted">
            <div
              className="h-full bg-primary transition-all duration-200"
              style={{ width: `${isActive ? Math.max(pct, 4) : pct}%` }}
            />
          </div>
          <div className="grid grid-cols-2 gap-3 text-xs sm:grid-cols-5">
            <Metric label="Processed" value={`${progress?.processed ?? 0} / ${progress?.total ?? 0}`} />
            <Metric label="Succeeded" value={String(progress?.succeeded ?? 0)} />
            <Metric label="Failed" value={String(progress?.failed ?? 0)} />
            <Metric label="Skipped" value={String(progress?.skipped ?? 0)} />
            <Metric label="Throughput" value={`${progress?.docs_per_min?.toFixed(1) ?? "0.0"} docs/m`} />
          </div>
        </CardContent>
      </Card>

      {/* Defaults for new folders */}
      <Card>
        <CardHeader>
          <CardTitle>New Folder Defaults</CardTitle>
          <CardDescription>
            Extensions and chunking options applied when adding a new tracked folder.
          </CardDescription>
        </CardHeader>
        <CardContent className="space-y-4">
          <div className="flex flex-wrap gap-2">
            {supportedExts.map((ext) => {
              const active = selectedExts.includes(ext);
              return (
                <button
                  key={ext}
                  type="button"
                  onClick={() => handleToggleExt(ext)}
                  className={`rounded-md border px-2.5 py-1 font-mono text-xs transition-colors ${
                    active
                      ? "border-primary bg-primary text-primary-foreground"
                      : "border-border bg-card text-muted-foreground hover:text-foreground"
                  }`}
                >
                  {ext}
                </button>
              );
            })}
          </div>
          <div className="grid grid-cols-1 gap-3 sm:grid-cols-3">
            <label className="space-y-1 text-xs">
              <span className="text-muted-foreground">Chunk size (chars)</span>
              <input
                type="number"
                min={200}
                max={8000}
                step={100}
                value={chunkSize}
                onChange={(e) => setChunkSize(Number(e.target.value) || 1000)}
                className="w-full rounded-md border border-border bg-background px-2.5 py-1.5 text-sm text-foreground"
              />
            </label>
            <label className="space-y-1 text-xs">
              <span className="text-muted-foreground">Chunk overlap (chars)</span>
              <input
                type="number"
                min={0}
                max={2000}
                step={20}
                value={chunkOverlap}
                onChange={(e) => setChunkOverlap(Number(e.target.value) || 0)}
                className="w-full rounded-md border border-border bg-background px-2.5 py-1.5 text-sm text-foreground"
              />
            </label>
            <label className="space-y-1 text-xs">
              <span className="text-muted-foreground">Max file size (MB)</span>
              <input
                type="number"
                min={1}
                max={2048}
                value={maxFileMb}
                onChange={(e) => setMaxFileMb(Number(e.target.value) || 100)}
                className="w-full rounded-md border border-border bg-background px-2.5 py-1.5 text-sm text-foreground"
              />
            </label>
          </div>
          <label className="block space-y-1 text-xs">
            <span className="text-muted-foreground">
              Exclude patterns (comma-separated globs)
            </span>
            <input
              type="text"
              value={excludeText}
              onChange={(e) => setExcludeText(e.target.value)}
              placeholder="**/node_modules/**, **/.git/**, **/*.tmp"
              className="w-full rounded-md border border-border bg-background px-2.5 py-1.5 font-mono text-xs text-foreground"
            />
          </label>
        </CardContent>
      </Card>

      {/* Tracked Folders */}
      <Card>
        <CardHeader>
          <div className="flex items-center justify-between">
            <CardTitle>Tracked Folders ({folders.length})</CardTitle>
            <Button variant="ghost" size="sm" disabled={!isTauri} onClick={() => void loadData()}>
              <RefreshCw className="h-3.5 w-3.5" />
            </Button>
          </div>
        </CardHeader>
        <CardContent>
          {folders.length === 0 ? (
            <div className="rounded-md border border-dashed border-border px-4 py-8 text-center text-xs text-muted-foreground">
              No folders tracked yet. Click <strong>Add folder</strong> to start indexing local
              documents.
            </div>
          ) : (
            <div className="divide-y divide-border rounded-md border border-border">
              {folders.map((folder) => (
                <div
                  key={folder.folder_id}
                  className="flex flex-wrap items-center justify-between gap-3 px-4 py-3"
                >
                  <div className="min-w-0 flex-1">
                    <div className="flex items-center gap-2">
                      <span className="truncate text-sm font-medium text-foreground">
                        {folder.display_name}
                      </span>
                      <Badge variant={folder.is_enabled ? "success" : "neutral"}>
                        {folder.is_enabled ? "enabled" : "paused"}
                      </Badge>
                    </div>
                    <div className="mt-0.5 truncate font-mono text-[11px] text-muted-foreground" title={folder.path}>
                      {folder.path}
                    </div>
                    <div className="mt-1 flex flex-wrap items-center gap-x-3 gap-y-1 text-[11px] text-muted-foreground">
                      <span>{folder.extensions.join(", ")}</span>
                      <span>{folder.stats?.indexed_documents ?? 0} docs</span>
                      <span>{folder.stats?.total_chunks ?? 0} chunks</span>
                      {(folder.stats?.failed_documents ?? 0) > 0 && (
                        <span className="text-destructive">
                          {folder.stats?.failed_documents} failed
                        </span>
                      )}
                    </div>
                  </div>
                  <div className="flex items-center gap-1.5">
                    <Button
                      variant="outline"
                      size="sm"
                      disabled={isActive || startingKey === folder.folder_id || removingFolderId === folder.folder_id}
                      onClick={() => void handleStart("incremental", folder.folder_id)}
                    >
                      {startingKey === folder.folder_id && (
                        <Loader2 className="h-3.5 w-3.5 animate-spin" />
                      )}
                      Scan
                    </Button>
                    <Button
                      variant="ghost"
                      size="sm"
                      disabled={togglingFolderId === folder.folder_id || removingFolderId === folder.folder_id}
                      onClick={() => void handleToggleFolderEnabled(folder)}
                    >
                      {togglingFolderId === folder.folder_id ? (
                        <Loader2 className="h-3.5 w-3.5 animate-spin" />
                      ) : folder.is_enabled ? (
                        "Disable"
                      ) : (
                        "Enable"
                      )}
                    </Button>
                    <Button
                      variant="ghost"
                      size="icon"
                      disabled={isActive || removingFolderId === folder.folder_id}
                      title="Remove folder"
                      onClick={() => void handleRemoveFolder(folder.folder_id)}
                    >
                      {removingFolderId === folder.folder_id ? (
                        <Loader2 className="h-4 w-4 animate-spin text-muted-foreground" />
                      ) : (
                        <Trash2 className="h-4 w-4 text-muted-foreground" />
                      )}
                    </Button>
                  </div>
                </div>
              ))}
            </div>
          )}
        </CardContent>
      </Card>

      {/* Failed Documents */}
      <Card>
        <CardHeader>
          <div className="flex items-center justify-between gap-2">
            <div className="flex items-center gap-2">
              <CardTitle>Failed Documents ({failedTotal})</CardTitle>
              {failedTotal > 0 && <AlertTriangle className="h-4 w-4 text-destructive" />}
            </div>
            <Button
              variant="outline"
              size="sm"
              disabled={!isTauri || failedTotal === 0 || isActive || retryingKey !== null}
              onClick={() => void handleRetry()}
            >
              {retryingKey === "all" ? (
                <Loader2 className="h-3.5 w-3.5 animate-spin" />
              ) : (
                <RotateCcw className="h-3.5 w-3.5" />
              )}
              Retry all
            </Button>
          </div>
          <CardDescription>
            Files that could not be parsed or read without affecting the rest of your index.
          </CardDescription>
        </CardHeader>
        <CardContent>
          {failed.length === 0 ? (
            <div className="rounded-md border border-dashed border-border px-4 py-6 text-center text-xs text-muted-foreground">
              No failed documents.
            </div>
          ) : (
            <div className="divide-y divide-border rounded-md border border-border">
              {failed.map((doc) => (
                <div
                  key={doc.document_id}
                  className="flex flex-wrap items-center justify-between gap-3 px-4 py-3 text-xs"
                >
                  <div className="min-w-0 flex-1">
                    <div className="flex items-center gap-2">
                      <span className="truncate font-medium text-foreground">{doc.filename}</span>
                      <Badge variant="destructive">{doc.error_code ?? "ERROR"}</Badge>
                      <span className="text-muted-foreground">retries: {doc.retry_count}</span>
                    </div>
                    <div className="mt-0.5 truncate font-mono text-[11px] text-muted-foreground">
                      {doc.path}
                    </div>
                    {doc.error_message && (
                      <div className="mt-1 text-destructive">{doc.error_message}</div>
                    )}
                  </div>
                  <Button
                    variant="outline"
                    size="sm"
                    disabled={isActive || retryingKey !== null}
                    onClick={() => void handleRetry([doc.document_id])}
                  >
                    {retryingKey === doc.document_id ? (
                      <Loader2 className="h-3 w-3 animate-spin" />
                    ) : (
                      <RotateCcw className="h-3 w-3" />
                    )}
                    Retry
                  </Button>
                </div>
              ))}
            </div>
          )}
        </CardContent>
      </Card>
        </>
      )}

      {chunksDoc && (
        <DocumentChunksModal doc={chunksDoc} onClose={() => setChunksDoc(null)} />
      )}
    </div>
  );
}

function Metric({ label, value }: { label: string; value: string }) {
  return (
    <div className="rounded-md border border-border bg-muted/40 px-3 py-2">
      <div className="text-[11px] text-muted-foreground">{label}</div>
      <div className="mt-0.5 font-medium text-foreground">{value}</div>
    </div>
  );
}
