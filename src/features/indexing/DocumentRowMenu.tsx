import { useEffect, useRef, useState } from "react";
import {
  Copy,
  ExternalLink,
  Eye,
  FolderOpen,
  MoreVertical,
  RefreshCw,
  ShieldAlert,
  Sparkles,
  Trash2,
} from "lucide-react";
import type { IndexedDocumentItem } from "@/types/ipc";

interface DocumentRowMenuProps {
  doc: IndexedDocumentItem;
  isBusy: boolean;
  onOpen: () => void;
  onReveal: () => void;
  onCopyPath: () => void;
  onViewChunks: () => void;
  onReindex: () => void;
  onReembed: () => void;
  onForceIndex: () => void;
  onUnindex: () => void;
}

export function DocumentRowMenu({
  doc,
  isBusy,
  onOpen,
  onReveal,
  onCopyPath,
  onViewChunks,
  onReindex,
  onReembed,
  onForceIndex,
  onUnindex,
}: DocumentRowMenuProps) {
  const [open, setOpen] = useState(false);
  const containerRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    if (!open) return;
    const onMouseDown = (e: MouseEvent) => {
      if (containerRef.current && !containerRef.current.contains(e.target as Node)) {
        setOpen(false);
      }
    };
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === "Escape") setOpen(false);
    };
    window.addEventListener("mousedown", onMouseDown);
    window.addEventListener("keydown", onKeyDown);
    return () => {
      window.removeEventListener("mousedown", onMouseDown);
      window.removeEventListener("keydown", onKeyDown);
    };
  }, [open]);

  const isDeleted = doc.status === "deleted";
  const isGarbled = doc.error_code === "CORRUPTED_TEXT_ENCODING";
  const canViewChunks = doc.chunk_count > 0;
  const canReembed = doc.status === "indexed" && doc.chunk_count > 0;
  const canUnindex = doc.status !== "deleted" && !(doc.status === "excluded" && doc.error_code === "USER_EXCLUDED");

  const run = (fn: () => void) => {
    setOpen(false);
    fn();
  };

  return (
    <div ref={containerRef} className="relative">
      <button
        type="button"
        aria-label={`Actions for ${doc.filename}`}
        onClick={() => setOpen((v) => !v)}
        className="inline-flex h-8 w-8 items-center justify-center rounded-md text-muted-foreground transition-colors hover:bg-muted hover:text-foreground"
      >
        <MoreVertical className="h-4 w-4" />
      </button>

      {open && (
        <div
          role="menu"
          className="absolute right-0 z-30 mt-1 w-56 rounded-lg border border-border bg-card py-1.5 text-xs shadow-lg"
        >
          <MenuItem
            icon={<ExternalLink className="h-3.5 w-3.5" />}
            label="Open file"
            disabled={isDeleted}
            onClick={() => run(onOpen)}
          />
          <MenuItem
            icon={<FolderOpen className="h-3.5 w-3.5" />}
            label="Open file location"
            disabled={isDeleted}
            onClick={() => run(onReveal)}
          />
          <MenuItem
            icon={<Copy className="h-3.5 w-3.5" />}
            label="Copy file path"
            onClick={() => run(onCopyPath)}
          />

          <div className="my-1 border-t border-border" />

          <MenuItem
            icon={<Eye className="h-3.5 w-3.5" />}
            label={`View chunks (${doc.chunk_count})`}
            disabled={!canViewChunks}
            onClick={() => run(onViewChunks)}
          />

          <div className="my-1 border-t border-border" />

          <MenuItem
            icon={<RefreshCw className="h-3.5 w-3.5" />}
            label="Re-index file"
            disabled={isDeleted || isBusy}
            onClick={() => run(onReindex)}
          />
          {canReembed && (
            <MenuItem
              icon={<Sparkles className="h-3.5 w-3.5" />}
              label="Redo embedding"
              disabled={isBusy}
              onClick={() => run(onReembed)}
            />
          )}
          {isGarbled && (
            <MenuItem
              icon={<ShieldAlert className="h-3.5 w-3.5 text-warning" />}
              label="Force index (ignore encoding check)"
              disabled={isDeleted || isBusy}
              onClick={() => run(onForceIndex)}
            />
          )}

          {canUnindex && (
            <>
              <div className="my-1 border-t border-border" />
              <MenuItem
                icon={<Trash2 className="h-3.5 w-3.5" />}
                label="Unindex file"
                destructive
                disabled={isBusy}
                onClick={() => run(onUnindex)}
              />
            </>
          )}
        </div>
      )}
    </div>
  );
}

function MenuItem({
  icon,
  label,
  disabled,
  destructive,
  onClick,
}: {
  icon: React.ReactNode;
  label: string;
  disabled?: boolean;
  destructive?: boolean;
  onClick: () => void;
}) {
  return (
    <button
      type="button"
      role="menuitem"
      disabled={disabled}
      onClick={onClick}
      className={`flex w-full items-center gap-2.5 px-3 py-1.5 text-left transition-colors disabled:pointer-events-none disabled:opacity-40 ${
        destructive
          ? "text-destructive hover:bg-destructive/10"
          : "text-foreground hover:bg-muted"
      }`}
    >
      <span className="shrink-0 opacity-80">{icon}</span>
      <span className="truncate">{label}</span>
    </button>
  );
}
