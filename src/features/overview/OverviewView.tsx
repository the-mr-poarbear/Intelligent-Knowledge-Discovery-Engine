import { Activity, Cpu, Database, FileText, FlaskConical, HardDrive, RefreshCw } from "lucide-react";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { formatBytes, formatUptime } from "@/lib/utils";
import type { OverviewSnapshot, PingResult } from "@/types/ipc";

interface OverviewViewProps {
  overview: OverviewSnapshot | null;
  lastPing: PingResult | null;
  error: string | null;
  isTauri: boolean;
  activeTab: "summary" | "evaluation";
  onTabChange: (tab: "summary" | "evaluation") => void;
  onRefresh: () => void;
  onPing: () => void;
}

export function OverviewView({
  overview,
  lastPing,
  error,
  isTauri,
  activeTab: tab,
  onTabChange: setTab,
  onRefresh,
  onPing,
}: OverviewViewProps) {

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-start justify-between gap-4">
        <div>
          <h1 className="text-xl font-semibold tracking-tight text-foreground">Overview</h1>
          <p className="mt-1 text-sm text-muted-foreground">
            Local engine health, storage usage, and retrieval evaluation summary.
          </p>
        </div>
        <div className="flex items-center gap-2">
          <div className="inline-flex rounded-md border border-border bg-muted p-0.5">
            <button
              type="button"
              onClick={() => setTab("summary")}
              className={`rounded px-3 py-1 text-xs font-medium transition-colors ${
                tab === "summary"
                  ? "bg-card text-foreground shadow-xs"
                  : "text-muted-foreground hover:text-foreground"
              }`}
            >
              Summary
            </button>
            <button
              type="button"
              onClick={() => setTab("evaluation")}
              className={`inline-flex items-center gap-1.5 rounded px-3 py-1 text-xs font-medium transition-colors ${
                tab === "evaluation"
                  ? "bg-card text-foreground shadow-xs"
                  : "text-muted-foreground hover:text-foreground"
              }`}
            >
              <FlaskConical className="h-3.5 w-3.5" />
              Evaluation
            </button>
          </div>
          {isTauri && (
            <>
              <Button variant="outline" size="sm" onClick={onPing}>
                <Activity className="h-3.5 w-3.5" />
                Ping IPC
              </Button>
              <Button variant="outline" size="sm" onClick={onRefresh}>
                <RefreshCw className="h-3.5 w-3.5" />
                Refresh
              </Button>
            </>
          )}
        </div>
      </div>

      {!isTauri && (
        <div className="rounded-lg border border-warning/30 bg-warning/10 px-4 py-3 text-sm text-foreground">
          Running outside the Tauri desktop runtime — native stdio IPC to the Python engine is
          unavailable. Launch with <code className="rounded bg-muted px-1.5 py-0.5 text-xs">npm run tauri dev</code> to connect.
        </div>
      )}

      {error && (
        <div className="rounded-lg border border-destructive/30 bg-destructive/10 px-4 py-3 text-sm text-foreground">
          {error}
        </div>
      )}

      {tab === "summary" ? (
        <>
          <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-4">
            <StatCard
              title="Indexed documents"
              value={overview ? String(overview.stats.indexed_documents) : "—"}
              hint={
                overview
                  ? `${overview.stats.tracked_folders} folder${overview.stats.tracked_folders === 1 ? "" : "s"}${
                      (overview.stats.empty_text_documents ?? 0) > 0
                        ? ` · ${overview.stats.empty_text_documents} empty/scanned`
                        : ""
                    }`
                  : "Waiting for engine"
              }
              icon={<FileText className="h-4 w-4 text-muted-foreground" />}
            />
            <StatCard
              title="Indexed chunks"
              value={overview ? String(overview.stats.total_chunks) : "—"}
              hint={
                overview
                  ? `${overview.stats.failed_documents} failed`
                  : "Phase 2 pipeline"
              }
              icon={<Database className="h-4 w-4 text-muted-foreground" />}
            />
            <StatCard
              title="Storage usage"
              value={overview ? formatBytes(overview.storage.total_bytes) : "—"}
              hint={
                overview
                  ? `Models ${formatBytes(overview.storage.models_bytes)}`
                  : "SQLite + Qdrant"
              }
              icon={<HardDrive className="h-4 w-4 text-muted-foreground" />}
            />
            <StatCard
              title="Last sync"
              value={
                overview?.stats.last_sync_at
                  ? new Date(overview.stats.last_sync_at).toLocaleString()
                  : "Never"
              }
              hint={
                lastPing
                  ? `IPC ok · ${lastPing.memory_mb.toFixed(1)} MB`
                  : overview
                    ? `Uptime ${formatUptime(overview.uptime_ms)}`
                    : "Not connected"
              }
              icon={<Cpu className="h-4 w-4 text-muted-foreground" />}
            />
          </div>

          <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
            <Card>
              <CardHeader>
                <div className="flex items-center justify-between gap-2">
                  <CardTitle>Local Engine Status</CardTitle>
                  <Badge variant={overview ? "success" : "neutral"}>
                    {overview ? `Phase ${overview.phase} ready` : "Disconnected"}
                  </Badge>
                </div>
                <CardDescription>
                  Communication runs exclusively over stdio JSON-RPC 2.0 (no HTTP server).
                </CardDescription>
              </CardHeader>
              <CardContent className="space-y-2.5 text-xs">
                <InfoRow
                  label="Engine version"
                  value={overview ? `v${overview.engine_version}` : "—"}
                />
                <InfoRow
                  label="Python runtime"
                  value={lastPing ? `Python ${lastPing.python_version}` : "—"}
                />
                <InfoRow label="Process ID" value={overview ? String(overview.pid) : "—"} />
                <InfoRow
                  label="Memory (RSS)"
                  value={overview ? `${overview.memory_mb.toFixed(1)} MB` : "—"}
                />
                <InfoRow
                  label="Data root"
                  value={overview ? overview.paths.root : "—"}
                  mono
                />
              </CardContent>
            </Card>

            <Card>
              <CardHeader>
                <div className="flex items-center justify-between gap-2">
                  <CardTitle>Embedding Model</CardTitle>
                  <Badge variant={overview?.model.is_cached ? "success" : "warning"}>
                    {overview?.model.is_cached ? "Cached locally" : "Not downloaded"}
                  </Badge>
                </div>
                <CardDescription>
                  BGE-M3 via sentence-transformers (local cache only, strictly offline after setup).
                </CardDescription>
              </CardHeader>
              <CardContent className="space-y-2.5 text-xs">
                <InfoRow
                  label="Model ID"
                  value={overview?.model.model_id ?? "BAAI/bge-m3"}
                  mono
                />
                <InfoRow
                  label="Library"
                  value={overview?.model.library ?? "sentence-transformers"}
                />
                <InfoRow
                  label="Cache size"
                  value={overview ? formatBytes(overview.model.size_bytes) : "—"}
                />
                <InfoRow
                  label="Local folder"
                  value={overview?.model.local_dir ?? "%LOCALAPPDATA%\\LocalKnowledgeDiscoveryEngine\\models\\BAAI--bge-m3"}
                  mono
                />
              </CardContent>
            </Card>
          </div>

          <Card>
            <CardHeader>
              <CardTitle>Recent Activity</CardTitle>
              <CardDescription>
                Latest file discovery, indexing, rename, deletion, and failure events from SQLite.
              </CardDescription>
            </CardHeader>
            <CardContent>
              {!overview || overview.recent_activity.length === 0 ? (
                <div className="rounded-md border border-dashed border-border px-4 py-8 text-center text-xs text-muted-foreground">
                  No indexing events yet. Add a folder in Indexing and start a scan.
                </div>
              ) : (
                <div className="divide-y divide-border rounded-md border border-border">
                  {overview.recent_activity.slice(0, 12).map((evt) => (
                    <div
                      key={evt.event_id}
                      className="flex flex-wrap items-center justify-between gap-2 px-3.5 py-2.5 text-xs"
                    >
                      <div className="flex min-w-0 items-center gap-2.5">
                        <Badge
                          variant={
                            evt.event_type === "failed"
                              ? "destructive"
                              : evt.event_type === "indexed"
                                ? "success"
                                : "neutral"
                          }
                        >
                          {evt.event_type}
                        </Badge>
                        <span className="truncate font-mono text-[11px] text-foreground" title={evt.path}>
                          {evt.path}
                        </span>
                      </div>
                      <span className="shrink-0 text-[11px] text-muted-foreground">
                        {new Date(evt.created_at).toLocaleTimeString()}
                      </span>
                    </div>
                  ))}
                </div>
              )}
            </CardContent>
          </Card>
        </>
      ) : (
        <Card>
          <CardHeader>
            <div className="flex items-center justify-between gap-2">
              <CardTitle>Retrieval Evaluation</CardTitle>
              <Badge variant="neutral">Scheduled for Phase 6</Badge>
            </div>
            <CardDescription>
              Define test queries, label relevant documents, and compare BM25, dense BGE-M3, hybrid
              RRF, and cross-encoder reranking pipelines.
            </CardDescription>
          </CardHeader>
          <CardContent className="space-y-4">
            <div className="grid grid-cols-1 gap-3 sm:grid-cols-2 lg:grid-cols-4">
              {["Recall@K", "Precision@K", "MRR", "NDCG@K"].map((metric) => (
                <div
                  key={metric}
                  className="rounded-md border border-border bg-muted/40 px-3.5 py-3"
                >
                  <div className="text-xs font-medium text-foreground">{metric}</div>
                  <div className="mt-1 text-[11px] text-muted-foreground">No benchmark runs yet</div>
                </div>
              ))}
            </div>
            <div className="rounded-md border border-dashed border-border px-4 py-6 text-xs text-muted-foreground">
              The evaluation runner will also be available headlessly via the Python CLI (
              <code className="rounded bg-muted px-1 py-0.5">lkde-eval</code>) so benchmarks can
              run reproducibly against any chunking or embedding configuration.
            </div>
          </CardContent>
        </Card>
      )}
    </div>
  );
}

function StatCard({
  title,
  value,
  hint,
  icon,
}: {
  title: string;
  value: string;
  hint: string;
  icon: React.ReactNode;
}) {
  return (
    <Card>
      <CardHeader className="flex flex-row items-center justify-between space-y-0 pb-2">
        <CardTitle className="text-xs font-medium text-muted-foreground">{title}</CardTitle>
        {icon}
      </CardHeader>
      <CardContent>
        <div className="truncate text-2xl font-semibold tracking-tight text-foreground">{value}</div>
        <p className="mt-1 truncate text-xs text-muted-foreground">{hint}</p>
      </CardContent>
    </Card>
  );
}

function InfoRow({ label, value, mono }: { label: string; value: string; mono?: boolean }) {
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
