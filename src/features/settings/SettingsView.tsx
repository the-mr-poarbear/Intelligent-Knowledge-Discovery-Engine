import { FlaskConical } from "lucide-react";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { formatBytes } from "@/lib/utils";
import type { OverviewSnapshot } from "@/types/ipc";

interface SettingsViewProps {
  overview: OverviewSnapshot | null;
  onOpenEvaluation: () => void;
}

export function SettingsView({ overview, onOpenEvaluation }: SettingsViewProps) {
  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-start justify-between gap-4">
        <div>
          <h1 className="text-xl font-semibold tracking-tight text-foreground">Settings</h1>
          <p className="mt-1 text-sm text-muted-foreground">
            Local model storage, retrieval preferences, and storage paths.
          </p>
        </div>
        <Button variant="outline" size="sm" onClick={onOpenEvaluation}>
          <FlaskConical className="h-3.5 w-3.5" />
          Open Evaluation
        </Button>
      </div>

      <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
        <Card>
          <CardHeader>
            <div className="flex items-center justify-between">
              <CardTitle>Embedding Model</CardTitle>
              <Badge variant={overview?.model.is_cached ? "success" : "warning"}>
                {overview?.model.is_cached ? "Cached" : "Prompt on first use"}
              </Badge>
            </div>
            <CardDescription>
              First-use download stores BGE-M3 locally; afterward the app stays strictly offline.
            </CardDescription>
          </CardHeader>
          <CardContent className="space-y-2.5 text-xs">
            <Row label="Default model" value={overview?.model.model_id ?? "BAAI/bge-m3"} mono />
            <Row
              label="Backend library"
              value={overview?.model.library ?? "sentence-transformers"}
            />
            <Row label="Offline mode" value="Enabled after download" />
            <Row
              label="Model directory"
              value={
                overview?.paths.models_dir ??
                "%LOCALAPPDATA%\\LocalKnowledgeDiscoveryEngine\\models"
              }
              mono
            />
          </CardContent>
        </Card>

        <Card>
          <CardHeader>
            <CardTitle>Local Storage</CardTitle>
            <CardDescription>
              SQLite is the source of truth; Qdrant and FTS5 indexes remain rebuildable.
            </CardDescription>
          </CardHeader>
          <CardContent className="space-y-2.5 text-xs">
            <Row label="SQLite DB" value={overview?.paths.sqlite_path ?? "—"} mono />
            <Row label="Qdrant store" value={overview?.paths.qdrant_dir ?? "—"} mono />
            <Row label="Logs" value={overview?.paths.log_path ?? "—"} mono />
            <Row
              label="Total disk usage"
              value={overview ? formatBytes(overview.storage.total_bytes) : "—"}
            />
          </CardContent>
        </Card>
      </div>

      <Card>
        <CardHeader>
          <div className="flex items-center justify-between">
            <CardTitle>Retrieval & Preferences</CardTitle>
            <Badge variant="neutral">Phase 4+</Badge>
          </div>
          <CardDescription>
            RRF fusion parameters, cross-encoder reranking toggle, startup consistency scan, and
            log verbosity will become editable here as backend settings persist to SQLite.
          </CardDescription>
        </CardHeader>
        <CardContent>
          <div className="rounded-md border border-dashed border-border px-4 py-6 text-xs text-muted-foreground">
            Interactive settings editing requires the SQLite schema introduced in Phase 2.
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
