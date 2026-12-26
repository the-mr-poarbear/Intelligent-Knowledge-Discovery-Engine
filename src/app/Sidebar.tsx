import { FolderSearch, LayoutDashboard, Search, Settings, RefreshCw } from "lucide-react";
import { cn } from "@/lib/utils";
import type { HostEngineStatus, NavSection } from "@/types/ipc";

interface SidebarProps {
  active: NavSection;
  onSelect: (section: NavSection) => void;
  engineStatus: HostEngineStatus | null;
  engineMemoryMb: number | null;
  isTauri: boolean;
  onRestart: () => void;
}

const NAV_ITEMS: Array<{
  id: NavSection;
  label: string;
  icon: typeof LayoutDashboard;
}> = [
  { id: "overview", label: "Overview", icon: LayoutDashboard },
  { id: "indexing", label: "Indexing", icon: FolderSearch },
  { id: "search", label: "Search", icon: Search },
  { id: "settings", label: "Settings", icon: Settings },
];

export function Sidebar({
  active,
  onSelect,
  engineStatus,
  engineMemoryMb,
  isTauri,
  onRestart,
}: SidebarProps) {
  const state = isTauri ? (engineStatus?.state ?? "starting") : "browser";
  const dotClass =
    state === "ready"
      ? "bg-success"
      : state === "starting"
        ? "bg-warning animate-pulse"
        : state === "error" || state === "disconnected"
          ? "bg-destructive"
          : "bg-muted-foreground/60";

  const label =
    state === "ready"
      ? "Engine ready"
      : state === "starting"
        ? "Starting engine…"
        : state === "error"
          ? "Engine error"
          : state === "disconnected"
            ? "Disconnected"
            : "UI preview only";

  return (
    <aside className="flex h-full w-60 shrink-0 flex-col border-r border-sidebar-border bg-sidebar">
      <div className="flex items-center gap-2.5 px-5 py-5">
        <div className="flex h-8 w-8 items-center justify-center rounded-lg bg-primary text-xs font-semibold tracking-tight text-primary-foreground">
          LK
        </div>
        <div className="min-w-0">
          <div className="truncate text-sm font-semibold leading-tight text-foreground">
            Knowledge Engine
          </div>
          <div className="truncate text-[11px] text-muted-foreground">Local-first discovery</div>
        </div>
      </div>

      <nav className="flex-1 space-y-1 px-3 py-2" aria-label="Main navigation">
        {NAV_ITEMS.map(({ id, label: itemLabel, icon: Icon }) => {
          const isActive = active === id;
          return (
            <button
              key={id}
              type="button"
              onClick={() => onSelect(id)}
              className={cn(
                "flex w-full items-center gap-2.5 rounded-md px-3 py-2 text-left text-sm font-medium transition-colors",
                isActive
                  ? "bg-card text-foreground shadow-xs ring-1 ring-border"
                  : "text-muted-foreground hover:bg-card/60 hover:text-foreground",
              )}
            >
              <Icon className="h-4 w-4 shrink-0" />
              <span>{itemLabel}</span>
            </button>
          );
        })}
      </nav>

      <div className="border-t border-sidebar-border p-3">
        <div className="rounded-md border border-border bg-card p-3">
          <div className="flex items-center justify-between gap-2">
            <div className="flex items-center gap-2 min-w-0">
              <span className={cn("h-2 w-2 shrink-0 rounded-full", dotClass)} />
              <span className="truncate text-xs font-medium text-foreground">{label}</span>
            </div>
            {isTauri && (
              <button
                type="button"
                onClick={onRestart}
                title="Restart Python engine"
                className="rounded p-1 text-muted-foreground transition-colors hover:bg-muted hover:text-foreground"
              >
                <RefreshCw className="h-3.5 w-3.5" />
              </button>
            )}
          </div>
          <div className="mt-1.5 flex items-center justify-between text-[11px] text-muted-foreground">
            <span>
              {engineStatus?.pid ? `PID ${engineStatus.pid}` : isTauri ? "No PID" : "No IPC"}
            </span>
            <span>{engineMemoryMb !== null ? `${engineMemoryMb.toFixed(1)} MB` : "Stdio RPC"}</span>
          </div>
        </div>
      </div>
    </aside>
  );
}
