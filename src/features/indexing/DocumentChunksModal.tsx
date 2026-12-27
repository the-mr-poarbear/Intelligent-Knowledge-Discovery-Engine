import { useEffect, useMemo, useState } from "react";
import { Check, Copy, ExternalLink, Search, X } from "lucide-react";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { ipc } from "@/lib/ipc";
import type { DocumentPreview, IndexedDocumentItem, SourceLocation } from "@/types/ipc";

interface DocumentChunksModalProps {
  doc: IndexedDocumentItem;
  onClose: () => void;
}

export function DocumentChunksModal({ doc, onClose }: DocumentChunksModalProps) {
  const [preview, setPreview] = useState<DocumentPreview | null>(null);
  const [filterText, setFilterText] = useState("");
  const [error, setError] = useState<string | null>(null);
  const [copiedId, setCopiedId] = useState<string | null>(null);

  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === "Escape") onClose();
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [onClose]);

  useEffect(() => {
    setError(null);
    setPreview(null);
    void ipc
      .getDocumentPreview(doc.document_id, undefined, 500)
      .then((res) => setPreview(res))
      .catch((err) => setError(err instanceof Error ? err.message : String(err)));
  }, [doc.document_id]);

  const filteredChunks = useMemo(() => {
    const all = preview?.chunks ?? [];
    const needle = filterText.trim().toLowerCase();
    if (!needle) return all;
    return all.filter((c) => c.text.toLowerCase().includes(needle));
  }, [preview, filterText]);

  const handleCopy = async (chunkId: string, text: string) => {
    try {
      await navigator.clipboard.writeText(text);
      setCopiedId(chunkId);
      setTimeout(() => setCopiedId((prev) => (prev === chunkId ? null : prev)), 1500);
    } catch {
      // Clipboard may be unavailable in restricted environments.
    }
  };

  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center bg-black/50 p-4 backdrop-blur-[1px]"
      onMouseDown={(e) => {
        if (e.target === e.currentTarget) onClose();
      }}
    >
      <div
        role="dialog"
        aria-modal="true"
        className="flex max-h-[85vh] w-full max-w-3xl flex-col overflow-hidden rounded-xl border border-border bg-card shadow-2xl"
      >
        {/* Header */}
        <div className="flex items-start justify-between gap-3 border-b border-border px-5 py-4">
          <div className="min-w-0">
            <div className="flex flex-wrap items-center gap-2">
              <h2 className="truncate text-base font-semibold text-foreground" dir="auto">
                {doc.title || doc.filename}
              </h2>
              <Badge variant="neutral">{doc.chunk_count} chunks</Badge>
              {doc.page_count !== null && <Badge variant="neutral">{doc.page_count} pages</Badge>}
            </div>
            <div className="mt-0.5 truncate font-mono text-[11px] text-muted-foreground" title={doc.path}>
              {doc.path}
            </div>
          </div>
          <Button variant="ghost" size="icon" onClick={onClose} title="Close (Esc)">
            <X className="h-4 w-4" />
          </Button>
        </div>

        {/* Filter bar */}
        <div className="flex items-center justify-between gap-3 border-b border-border bg-muted/30 px-5 py-2.5">
          <div className="flex flex-1 items-center gap-2 rounded-md border border-border bg-background px-2.5 py-1.5 text-xs">
            <Search className="h-3.5 w-3.5 text-muted-foreground" />
            <input
              type="text"
              dir="auto"
              value={filterText}
              onChange={(e) => setFilterText(e.target.value)}
              placeholder="Filter text inside chunks…"
              className="w-full bg-transparent text-xs text-foreground placeholder:text-muted-foreground focus:outline-none [unicode-bidi:plaintext]"
            />
          </div>
          <span className="shrink-0 text-[11px] text-muted-foreground">
            {preview ? `${filteredChunks.length} shown` : "Loading…"}
          </span>
        </div>

        {/* Body */}
        <div className="flex-1 space-y-3 overflow-y-auto p-5 text-xs">
          {error && (
            <div className="rounded-md border border-destructive/30 bg-destructive/10 px-3 py-2 text-foreground">
              {error}
            </div>
          )}

          {!preview && !error && (
            <div className="py-10 text-center text-muted-foreground">Loading chunks…</div>
          )}

          {preview && filteredChunks.length === 0 && (
            <div className="rounded-md border border-dashed border-border py-10 text-center text-muted-foreground">
              No chunks match your filter.
            </div>
          )}

          {filteredChunks.map((chunk) => (
            <div
              key={chunk.chunk_id}
              className="rounded-lg border border-border bg-background/60 p-3.5"
            >
              <div className="mb-2 flex flex-wrap items-center justify-between gap-2 text-[11px] text-muted-foreground">
                <div className="flex flex-wrap items-center gap-2">
                  <span className="font-semibold text-foreground">Chunk #{chunk.chunk_index}</span>
                  <Badge variant="neutral" className="text-[10px]">
                    {formatLocation(chunk.location)}
                  </Badge>
                  <span>
                    {chunk.char_count} chars · ~{chunk.token_count} tokens
                  </span>
                </div>
                <div className="flex items-center gap-1.5">
                  <button
                    type="button"
                    onClick={() => void handleCopy(chunk.chunk_id, chunk.text)}
                    className="inline-flex items-center gap-1 rounded border border-border px-2 py-0.5 text-[10px] text-muted-foreground hover:bg-muted hover:text-foreground"
                  >
                    {copiedId === chunk.chunk_id ? (
                      <>
                        <Check className="h-3 w-3 text-success" />
                        Copied
                      </>
                    ) : (
                      <>
                        <Copy className="h-3 w-3" />
                        Copy
                      </>
                    )}
                  </button>
                  {chunk.location.page && (
                    <button
                      type="button"
                      onClick={() => void ipc.openDocument(doc.path, chunk.location)}
                      className="inline-flex items-center gap-1 rounded border border-border px-2 py-0.5 text-[10px] text-foreground hover:bg-muted"
                    >
                      <ExternalLink className="h-3 w-3" />
                      p.{chunk.location.page}
                    </button>
                  )}
                </div>
              </div>
              <div
                dir="auto"
                className="whitespace-pre-wrap break-words text-start leading-relaxed text-foreground [unicode-bidi:plaintext]"
              >
                {chunk.text}
              </div>
            </div>
          ))}
        </div>
      </div>
    </div>
  );
}

function formatLocation(loc: SourceLocation): string {
  if (loc.page) return `Page ${loc.page}`;
  if (loc.heading_path && loc.heading_path.length > 0) return loc.heading_path.join(" › ");
  if (loc.line_start) {
    return loc.line_end && loc.line_end !== loc.line_start
      ? `Lines ${loc.line_start}–${loc.line_end}`
      : `Line ${loc.line_start}`;
  }
  if (loc.para_start) return `Para ${loc.para_start}`;
  return "Text";
}
