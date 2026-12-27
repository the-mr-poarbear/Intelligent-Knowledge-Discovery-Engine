import { useEffect, useState } from "react";
import { open } from "@tauri-apps/plugin-dialog";
import { Database, Download, FlaskConical, FolderOpen, RotateCcw, Square } from "lucide-react";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { ipc } from "@/lib/ipc";
import { formatBytes } from "@/lib/utils";
import type { ModelLoadProgress, OverviewSnapshot, RetrievalConfig, SearchMode } from "@/types/ipc";

interface SettingsViewProps {
  overview: OverviewSnapshot | null;
  isTauri: boolean;
  modelProgress: ModelLoadProgress | null;
  onRefresh: () => void;
  onOpenEvaluation: () => void;
}

export function SettingsView({
  overview,
  isTauri,
  modelProgress,
  onRefresh,
  onOpenEvaluation,
}: SettingsViewProps) {
  const [error, setError] = useState<string | null>(null);
  const [notice, setNotice] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const [cancelling, setCancelling] = useState(false);
  const [retrievalCfg, setRetrievalCfg] = useState<RetrievalConfig>({
    default_mode: "hybrid",
    rrf_k: 60,
    dense_weight: 1.0,
    keyword_weight: 1.0,
    use_reranker: false,
    candidate_multiplier: 3,
  });

  useEffect(() => {
    if (!isTauri) return;
    void ipc
      .getRetrievalConfig()
      .then((res) => setRetrievalCfg(res.config))
      .catch(() => {});
  }, [isTauri]);

  const handleSaveRetrieval = async () => {
    if (!isTauri) return;
    try {
      setError(null);
      const res = await ipc.updateRetrievalConfig(retrievalCfg);
      setRetrievalCfg(res.config);
      setNotice("Retrieval settings saved.");
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    }
  };

  const isDownloading = modelProgress?.state === "downloading";

  useEffect(() => {
    const state = modelProgress?.state;
    if (state === "cancelled" || state === "completed" || state === "ready" || state === "error") {
      setCancelling(false);
      setNotice(null);
    }
  }, [modelProgress?.state]);
  const modelCached = Boolean(overview?.model.is_cached);
  const presets = overview?.model_presets ?? [];
  const activePresetId = overview?.model.preset_id ?? "bge-m3-onnx-int8";
  const activeLabel = overview?.model.label ?? overview?.model.model_id ?? "BGE-M3";

  const handleSelectPreset = async (presetId: string) => {
    if (!isTauri || presetId === activePresetId) return;
    try {
      setError(null);
      setNotice(null);
      setBusy(true);
      await ipc.setModelPreset(presetId);
      setNotice("Switched embedding model preset. Rebuild vectors if needed.");
      onRefresh();
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setBusy(false);
    }
  };

  const handleChooseLocalModel = async () => {
    if (!isTauri) return;
    try {
      setError(null);
      setNotice(null);
      const picked = await open({ directory: true, multiple: false });
      if (!picked || typeof picked !== "string") return;
      setBusy(true);
      await ipc.setModelDir(picked);
      setNotice("Local model folder configured. Engine will stay strictly offline.");
      onRefresh();
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setBusy(false);
    }
  };

  const handleResetModelDir = async () => {
    if (!isTauri) return;
    try {
      setError(null);
      setNotice(null);
      setBusy(true);
      await ipc.setModelDir(null);
      setNotice("Reset model directory to default cache location.");
      onRefresh();
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setBusy(false);
    }
  };

  const handleDownloadModel = async () => {
    if (!isTauri) return;
    try {
      setError(null);
      setNotice(null);
      setCancelling(false);
      await ipc.downloadModel();
      setNotice(`Downloading ${activeLabel} into local model cache...`);
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    }
  };

  const handleCancelDownload = async () => {
    if (!isTauri) return;
    try {
      setError(null);
      setCancelling(true);
      await ipc.cancelModelDownload();
      setNotice(`Cancelling ${activeLabel} download...`);
    } catch (err) {
      setCancelling(false);
      setError(err instanceof Error ? err.message : String(err));
    }
  };

  const handleRebuildVectors = async () => {
    if (!isTauri) return;
    try {
      setError(null);
      setNotice(null);
      const res = await ipc.rebuildVectorIndex();
      setNotice(`Vector rebuild started for ${res.total} document(s).`);
      onRefresh();
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    }
  };

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-start justify-between gap-4">
        <div>
          <h1 className="text-xl font-semibold tracking-tight text-foreground">Settings</h1>
          <p className="mt-1 text-sm text-muted-foreground">
            Local model storage, Qdrant vector persistence, and application preferences.
          </p>
        </div>
        <Button variant="outline" size="sm" onClick={onOpenEvaluation}>
          <FlaskConical className="h-3.5 w-3.5" />
          Open Evaluation
        </Button>
      </div>

      {error && (
        <div className="rounded-lg border border-destructive/30 bg-destructive/10 px-4 py-3 text-sm text-foreground">
          {error}
        </div>
      )}
      {notice && (
        <div className="rounded-lg border border-success/30 bg-success/10 px-4 py-3 text-sm text-foreground">
          {notice}
        </div>
      )}

      <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
        <Card>
          <CardHeader>
            <div className="flex items-center justify-between gap-2">
              <CardTitle>Embedding Model</CardTitle>
              <Badge variant={modelCached ? "success" : isDownloading ? "warning" : "warning"}>
                {isDownloading ? "Downloading…" : modelCached ? "Cached locally" : "Not downloaded"}
              </Badge>
            </div>
            <CardDescription>
              First-use download stores BGE-M3 locally; afterward the app stays strictly offline.
            </CardDescription>
          </CardHeader>
          <CardContent className="space-y-4">
            {presets.length > 0 && (
              <div className="space-y-1.5">
                <label className="block text-xs font-medium text-foreground">Model Preset</label>
                <select
                  value={activePresetId}
                  disabled={!isTauri || busy || isDownloading}
                  onChange={(e) => void handleSelectPreset(e.target.value)}
                  className="w-full rounded-md border border-border bg-background px-2.5 py-2 text-xs text-foreground disabled:opacity-60"
                >
                  {presets.map((preset) => (
                    <option key={preset.preset_id} value={preset.preset_id}>
                      {preset.label} · ~{preset.approx_size_mb} MB · {preset.dimension}-d ·{" "}
                      {preset.languages}
                    </option>
                  ))}
                </select>
                {overview?.model.notes && (
                  <p className="text-[11px] text-muted-foreground">{overview.model.notes}</p>
                )}
              </div>
            )}

            <div className="space-y-2.5 text-xs">
              <Row label="Repo ID" value={overview?.model.model_id ?? "Xenova/bge-m3"} mono />
              <Row label="Backend library" value={overview?.model.library ?? "onnxruntime"} />
              <Row
                label="Profile / dim"
                value={
                  overview?.model.profile_id
                    ? `${overview.model.profile_id} (${overview.model.dimension ?? 1024}-d)`
                    : "bge-m3:1024:v1"
                }
                mono
              />
              <Row label="Device" value={overview?.model.device ?? "cpu"} />
              <Row label="Cache size" value={overview ? formatBytes(overview.model.size_bytes) : "—"} />
              <Row
                label="Model directory"
                value={
                  overview?.model.local_dir ??
                  "%LOCALAPPDATA%\\LocalKnowledgeDiscoveryEngine\\models\\BAAI--bge-m3"
                }
                mono
              />
            </div>

            {(isDownloading || modelProgress?.message) && (
              <div className="space-y-2 rounded-md border border-border bg-muted/40 px-3 py-2.5 text-xs">
                {isDownloading && (
                  <div className="h-2 w-full overflow-hidden rounded-full bg-muted">
                    <div
                      className={`h-full bg-primary transition-all duration-200 ${
                        (modelProgress?.total_bytes ?? 0) === 0 ? "w-1/4 animate-pulse" : ""
                      }`}
                      style={
                        (modelProgress?.total_bytes ?? 0) > 0
                          ? { width: `${Math.min(100, Math.max(2, modelProgress?.percent ?? 0))}%` }
                          : undefined
                      }
                    />
                  </div>
                )}
                <div className="flex items-center justify-between gap-2 text-muted-foreground">
                  <span className="truncate">{modelProgress?.message ?? "Preparing download..."}</span>
                  {isDownloading && (modelProgress?.total_bytes ?? 0) > 0 && (
                    <span className="shrink-0 font-mono text-[11px] text-foreground">
                      {formatBytes(modelProgress?.downloaded_bytes ?? 0)} /{" "}
                      {formatBytes(modelProgress?.total_bytes ?? 0)} (
                      {(modelProgress?.percent ?? 0).toFixed(1)}%)
                    </span>
                  )}
                </div>
              </div>
            )}

            <div className="flex flex-wrap gap-2">
              {isDownloading ? (
                <Button
                  variant="outline"
                  size="sm"
                  disabled={cancelling}
                  onClick={() => void handleCancelDownload()}
                >
                  <Square className="h-3.5 w-3.5" />
                  {cancelling ? "Cancelling…" : "Cancel download"}
                </Button>
              ) : (
                <Button
                  size="sm"
                  disabled={!isTauri || busy || modelCached}
                  onClick={() => void handleDownloadModel()}
                >
                  <Download className="h-3.5 w-3.5" />
                  Download {activeLabel}
                </Button>
              )}
              <Button
                variant="outline"
                size="sm"
                disabled={!isTauri || busy || isDownloading}
                onClick={() => void handleChooseLocalModel()}
              >
                <FolderOpen className="h-3.5 w-3.5" />
                Use local folder…
              </Button>
              <Button
                variant="ghost"
                size="sm"
                disabled={!isTauri || busy || isDownloading}
                onClick={() => void handleResetModelDir()}
              >
                <RotateCcw className="h-3.5 w-3.5" />
                Reset path
              </Button>
            </div>
          </CardContent>
        </Card>

        <Card>
          <CardHeader>
            <div className="flex items-center justify-between gap-2">
              <CardTitle>Local Storage &amp; Qdrant</CardTitle>
              <Badge variant="neutral">
                {overview?.storage.vector_count ?? 0} vectors
              </Badge>
            </div>
            <CardDescription>
              SQLite is the source of truth; Qdrant and FTS5 indexes can always be rebuilt.
            </CardDescription>
          </CardHeader>
          <CardContent className="space-y-4">
            <div className="space-y-2.5 text-xs">
              <Row label="SQLite DB" value={overview?.paths.sqlite_path ?? "—"} mono />
              <Row label="Qdrant store" value={overview?.paths.qdrant_dir ?? "—"} mono />
              <Row
                label="Collection"
                value={overview?.storage.collection ?? "chunks__bge_m3__1024__v1"}
                mono
              />
              <Row
                label="Embedded docs"
                value={
                  overview
                    ? `${overview.stats.embedded_documents ?? 0} / ${overview.stats.indexed_documents}`
                    : "—"
                }
              />
              {(overview?.stats.empty_text_documents ?? 0) > 0 && (
                <Row
                  label="No extractable text"
                  value={`${overview?.stats.empty_text_documents} image-only PDF(s)`}
                />
              )}
              <Row label="Logs" value={overview?.paths.log_path ?? "—"} mono />
              <Row
                label="Total disk usage"
                value={overview ? formatBytes(overview.storage.total_bytes) : "—"}
              />
            </div>

            <Button
              variant="outline"
              size="sm"
              disabled={!isTauri || !modelCached || busy}
              onClick={() => void handleRebuildVectors()}
            >
              <Database className="h-3.5 w-3.5" />
              Rebuild Vector Index
            </Button>
          </CardContent>
        </Card>
      </div>

      <Card>
        <CardHeader>
          <div className="flex items-center justify-between">
            <CardTitle>Retrieval &amp; Ranking</CardTitle>
            <Badge variant="success">Active</Badge>
          </div>
          <CardDescription>
            Configure default search mode, RRF fusion constant, and retriever weights (saved in
            SQLite).
          </CardDescription>
        </CardHeader>
        <CardContent className="space-y-4">
          <div className="grid grid-cols-1 gap-3 text-xs sm:grid-cols-4">
            <label className="space-y-1">
              <span className="text-muted-foreground">Default mode</span>
              <select
                value={retrievalCfg.default_mode}
                onChange={(e) =>
                  setRetrievalCfg((c) => ({ ...c, default_mode: e.target.value as SearchMode }))
                }
                className="w-full rounded-md border border-border bg-background px-2.5 py-1.5 text-xs text-foreground"
              >
                <option value="hybrid">Hybrid (RRF)</option>
                <option value="dense">Semantic (Dense)</option>
                <option value="keyword">Keyword (BM25)</option>
              </select>
            </label>
            <label className="space-y-1">
              <span className="text-muted-foreground">RRF k</span>
              <input
                type="number"
                min={1}
                max={500}
                value={retrievalCfg.rrf_k}
                onChange={(e) =>
                  setRetrievalCfg((c) => ({ ...c, rrf_k: Number(e.target.value) || 60 }))
                }
                className="w-full rounded-md border border-border bg-background px-2.5 py-1.5 text-xs text-foreground"
              />
            </label>
            <label className="space-y-1">
              <span className="text-muted-foreground">Dense weight</span>
              <input
                type="number"
                min={0}
                max={10}
                step={0.1}
                value={retrievalCfg.dense_weight}
                onChange={(e) =>
                  setRetrievalCfg((c) => ({ ...c, dense_weight: Number(e.target.value) }))
                }
                className="w-full rounded-md border border-border bg-background px-2.5 py-1.5 text-xs text-foreground"
              />
            </label>
            <label className="space-y-1">
              <span className="text-muted-foreground">BM25 weight</span>
              <input
                type="number"
                min={0}
                max={10}
                step={0.1}
                value={retrievalCfg.keyword_weight}
                onChange={(e) =>
                  setRetrievalCfg((c) => ({ ...c, keyword_weight: Number(e.target.value) }))
                }
                className="w-full rounded-md border border-border bg-background px-2.5 py-1.5 text-xs text-foreground"
              />
            </label>
          </div>
          <div className="flex flex-wrap items-center justify-between gap-3">
            <label className="flex items-center gap-2 text-xs text-foreground">
              <input
                type="checkbox"
                checked={retrievalCfg.use_reranker}
                onChange={(e) =>
                  setRetrievalCfg((c) => ({ ...c, use_reranker: e.target.checked }))
                }
              />
              Enable cross-encoder reranking by default (when cached)
            </label>
            <Button
              variant="outline"
              size="sm"
              disabled={!isTauri}
              onClick={() => void handleSaveRetrieval()}
            >
              Save retrieval settings
            </Button>
          </div>
        </CardContent>
      </Card>
    </div>
  );
}

function Row({ label, value, mono }: { label: string; value: string; mono?: boolean }) {
  return (
    <div className="flex items-start justify-between gap-4 border-b border-border/60 pb-2 last:border-b-0 last:pb-0">
      <span className="shrink-0 text-muted-foreground">{label}</span>
      <span
        className={`min-w-0 truncate text-right text-foreground ${mono ? "font-mono text-[11px]" : "font-medium"}`}
        title={value}
      >
        {value}
      </span>
    </div>
  );
}
