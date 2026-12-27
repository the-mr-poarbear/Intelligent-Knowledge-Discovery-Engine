import { useCallback, useEffect, useState } from "react";
import { Sidebar } from "@/app/Sidebar";
import { IndexingView } from "@/features/indexing/IndexingView";
import { OverviewView } from "@/features/overview/OverviewView";
import { SearchView } from "@/features/search/SearchView";
import { SettingsView } from "@/features/settings/SettingsView";
import { ipc, isTauriRuntime } from "@/lib/ipc";
import type {
  HostEngineStatus,
  IndexingProgress,
  ModelLoadProgress,
  NavSection,
  OverviewSnapshot,
  PingResult,
} from "@/types/ipc";

export default function App() {
  const isTauri = isTauriRuntime();
  const [active, setActive] = useState<NavSection>("overview");
  const [overviewTab, setOverviewTab] = useState<"summary" | "evaluation">("summary");
  const [engineStatus, setEngineStatus] = useState<HostEngineStatus | null>(null);
  const [overview, setOverview] = useState<OverviewSnapshot | null>(null);
  const [indexingProgress, setIndexingProgress] = useState<IndexingProgress | null>(null);
  const [modelProgress, setModelProgress] = useState<ModelLoadProgress | null>(null);
  const [lastPing, setLastPing] = useState<PingResult | null>(null);
  const [error, setError] = useState<string | null>(null);

  const refreshAll = useCallback(async () => {
    if (!isTauri) return;
    try {
      const status = await ipc.getStatus();
      setEngineStatus(status);
      if (status.state === "ready") {
        const snap = await ipc.getOverview();
        setOverview(snap);
        setIndexingProgress(snap.indexing ?? null);
        setError(null);
      } else if (status.last_error) {
        setError(status.last_error);
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    }
  }, [isTauri]);

  const handlePing = useCallback(async () => {
    if (!isTauri) return;
    try {
      const res = await ipc.ping();
      setLastPing(res);
      setError(null);
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    }
  }, [isTauri]);

  const handleRestart = useCallback(async () => {
    if (!isTauri) return;
    try {
      setError(null);
      await ipc.restartEngine();
      await refreshAll();
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    }
  }, [isTauri, refreshAll]);

  useEffect(() => {
    if (!isTauri) return;

    void refreshAll();
    let unlisten: (() => void) | undefined;

    void ipc
      .onEngineEvent((evt) => {
        if (evt.method === "system.status") {
          void refreshAll();
        } else if (evt.method === "indexing.progress") {
          setIndexingProgress(evt.params as unknown as IndexingProgress);
        } else if (evt.method === "indexing.job_state") {
          void refreshAll();
        } else if (evt.method === "model.load_progress") {
          const payload = evt.params as unknown as ModelLoadProgress;
          setModelProgress(payload);
          if (
            payload.state === "completed" ||
            payload.state === "ready" ||
            payload.state === "cancelled" ||
            payload.state === "error"
          ) {
            void refreshAll();
          }
        }
      })
      .then((fn) => {
        unlisten = fn;
      });

    return () => {
      unlisten?.();
    };
  }, [isTauri, refreshAll]);

  return (
    <div className="flex h-full w-full overflow-hidden bg-background text-foreground">
      <Sidebar
        active={active}
        onSelect={setActive}
        engineStatus={engineStatus}
        engineMemoryMb={lastPing?.memory_mb ?? overview?.memory_mb ?? null}
        isTauri={isTauri}
        onRestart={() => void handleRestart()}
      />

      <main className="flex-1 overflow-y-auto px-8 py-7">
        <div className="mx-auto max-w-5xl">
          {active === "overview" && (
            <OverviewView
              overview={overview}
              lastPing={lastPing}
              error={error}
              isTauri={isTauri}
              activeTab={overviewTab}
              onTabChange={setOverviewTab}
              onRefresh={() => void refreshAll()}
              onPing={() => void handlePing()}
            />
          )}
          {active === "indexing" && (
            <IndexingView
              isTauri={isTauri}
              progress={indexingProgress}
              modelCached={Boolean(overview?.model.is_cached)}
              onOpenSettings={() => setActive("settings")}
              onDataChanged={() => void refreshAll()}
            />
          )}
          {active === "search" && <SearchView isTauri={isTauri} />}
          {active === "settings" && (
            <SettingsView
              overview={overview}
              isTauri={isTauri}
              modelProgress={modelProgress}
              onRefresh={() => void refreshAll()}
              onOpenEvaluation={() => {
                setOverviewTab("evaluation");
                setActive("overview");
              }}
            />
          )}
        </div>
      </main>
    </div>
  );
}
