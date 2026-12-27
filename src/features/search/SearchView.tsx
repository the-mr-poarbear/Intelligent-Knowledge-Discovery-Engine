import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  ExternalLink,
  FileText,
  FolderOpen,
  Search,
  SlidersHorizontal,
  Sparkles,
  X,
} from "lucide-react";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { ipc } from "@/lib/ipc";
import type {
  DocumentPreview,
  SearchFacets,
  SearchMode,
  SearchResponse,
  SearchResultItem,
  SourceLocation,
} from "@/types/ipc";

interface SearchViewProps {
  isTauri: boolean;
}

const MODES: Array<{ id: SearchMode; label: string }> = [
  { id: "hybrid", label: "Hybrid (RRF)" },
  { id: "dense", label: "Semantic" },
  { id: "keyword", label: "Keyword (BM25)" },
];

export function SearchView({ isTauri }: SearchViewProps) {
  const [query, setQuery] = useState("");
  const [mode, setMode] = useState<SearchMode>("hybrid");
  const [useReranker, setUseReranker] = useState(false);
  const [limit, setLimit] = useState(20);
  const [showFilters, setShowFilters] = useState(false);

  const [facets, setFacets] = useState<SearchFacets | null>(null);
  const [selectedFolder, setSelectedFolder] = useState<string>("");
  const [selectedExts, setSelectedExts] = useState<string[]>([]);
  const [dateFrom, setDateFrom] = useState("");
  const [dateTo, setDateTo] = useState("");

  const [response, setResponse] = useState<SearchResponse | null>(null);
  const [selectedHit, setSelectedHit] = useState<SearchResultItem | null>(null);
  const [preview, setPreview] = useState<DocumentPreview | null>(null);
  const [searching, setSearching] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const previewScrollRef = useRef<HTMLDivElement | null>(null);
  const matchedChunkRef = useRef<HTMLDivElement | null>(null);
  const previewRequestRef = useRef(0);

  useEffect(() => {
    if (!isTauri) return;
    void ipc
      .getSearchFacets()
      .then((res) => setFacets(res))
      .catch(() => {});
    void ipc
      .getRetrievalConfig()
      .then((res) => {
        setMode(res.config.default_mode);
        setUseReranker(res.config.use_reranker);
      })
      .catch(() => {});
  }, [isTauri]);

  const activeFilterCount =
    (selectedFolder ? 1 : 0) + selectedExts.length + (dateFrom ? 1 : 0) + (dateTo ? 1 : 0);

  const loadPreview = async (hit: SearchResultItem) => {
    const reqId = ++previewRequestRef.current;
    try {
      const data = await ipc.getDocumentPreview(hit.document_id, hit.chunk_id, 6);
      if (reqId === previewRequestRef.current) {
        setPreview(data);
      }
    } catch {
      if (reqId === previewRequestRef.current) {
        setPreview(null);
      }
    }
  };

  useEffect(() => {
    if (!preview || !selectedHit) return;
    const container = previewScrollRef.current;
    const target = matchedChunkRef.current;
    if (!container || !target) return;

    const frame = requestAnimationFrame(() => {
      const cRect = container.getBoundingClientRect();
      const tRect = target.getBoundingClientRect();
      const targetOffsetTop = tRect.top - cRect.top + container.scrollTop;
      const desiredTop =
        tRect.height >= container.clientHeight - 24
          ? Math.max(0, targetOffsetTop - 12)
          : Math.max(0, targetOffsetTop - (container.clientHeight - tRect.height) / 2);
      container.scrollTo({ top: desiredTop, behavior: "smooth" });
    });
    return () => cancelAnimationFrame(frame);
  }, [preview, selectedHit?.chunk_id]);

  const runSearch = useCallback(
    async (overrideMode?: SearchMode) => {
      if (!isTauri) return;
      const trimmed = query.trim();
      if (!trimmed) {
        setResponse(null);
        setSelectedHit(null);
        setPreview(null);
        return;
      }
      setSearching(true);
      setError(null);
      try {
        const afterTs = dateFrom
          ? Math.floor(new Date(dateFrom + "T00:00:00").getTime() / 1000)
          : null;
        const beforeTs = dateTo
          ? Math.floor(new Date(dateTo + "T23:59:59").getTime() / 1000)
          : null;
        const res = await ipc.searchQuery({
          query: trimmed,
          mode: overrideMode ?? mode,
          useReranker,
          limit,
          filters: {
            folder_ids: selectedFolder ? [selectedFolder] : [],
            file_exts: selectedExts,
            modified_after_ts: afterTs,
            modified_before_ts: beforeTs,
          },
        });
        setResponse(res);
        if (res.results.length > 0) {
          const first = res.results[0];
          setSelectedHit(first);
          void loadPreview(first);
        } else {
          setSelectedHit(null);
          setPreview(null);
        }
      } catch (err) {
        setError(err instanceof Error ? err.message : String(err));
      } finally {
        setSearching(false);
      }
    },
    [isTauri, query, mode, useReranker, limit, selectedFolder, selectedExts, dateFrom, dateTo],
  );

  const handleSelectHit = (hit: SearchResultItem) => {
    setSelectedHit(hit);
    void loadPreview(hit);
  };

  const handleOpenFile = async (path: string, location?: SourceLocation) => {
    try {
      setError(null);
      await ipc.openDocument(path, location);
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    }
  };

  const handleReveal = async (path: string) => {
    try {
      setError(null);
      await ipc.revealPath(path);
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    }
  };

  const toggleExt = (ext: string) => {
    setSelectedExts((prev) =>
      prev.includes(ext) ? prev.filter((item) => item !== ext) : [...prev, ext],
    );
  };

  const clearFilters = () => {
    setSelectedFolder("");
    setSelectedExts([]);
    setDateFrom("");
    setDateTo("");
  };

  const highlightTerms = useMemo(
    () =>
      (response?.query ?? query)
        .split(/[\s,.;:!?؟()[\]{}"']+/)
        .map((t) => t.trim())
        .filter((t) => t.length >= 2)
        .slice(0, 12),
    [response?.query, query],
  );

  return (
    <div className="space-y-4">
      <div className="flex flex-wrap items-start justify-between gap-3">
        <div>
          <h1 className="text-xl font-semibold tracking-tight text-foreground">Search</h1>
          <p className="mt-1 text-sm text-muted-foreground">
            Search your local documents using BGE-M3 semantics, BM25 keywords, or RRF hybrid fusion.
          </p>
        </div>
        {response && (
          <div className="flex items-center gap-2 text-[11px] text-muted-foreground">
            <Badge variant="neutral">
              {response.results.length} result{response.results.length === 1 ? "" : "s"} ·{" "}
              {response.latency_ms.total.toFixed(0)} ms
            </Badge>
            <span className="hidden font-mono sm:inline">
              emb {response.latency_ms.embed.toFixed(0)} · dense{" "}
              {response.latency_ms.dense.toFixed(0)} · kw {response.latency_ms.keyword.toFixed(0)}
              {response.reranked ? ` · rerank ${response.latency_ms.rerank.toFixed(0)}` : ""}
            </span>
          </div>
        )}
      </div>

      {!isTauri && (
        <div className="rounded-lg border border-warning/30 bg-warning/10 px-4 py-3 text-sm text-foreground">
          Local search requires running inside Tauri (
          <code className="rounded bg-muted px-1.5 py-0.5 text-xs">npm run tauri dev</code>).
        </div>
      )}

      {/* Search bar */}
      <form
        onSubmit={(e) => {
          e.preventDefault();
          void runSearch();
        }}
        className="flex flex-wrap items-center gap-2"
      >
        <div className="flex min-w-[260px] flex-1 items-center gap-2.5 rounded-lg border border-border bg-card px-3.5 py-2 focus-within:ring-2 focus-within:ring-ring">
          <Search className="h-4 w-4 shrink-0 text-muted-foreground" />
          <input
            type="text"
            dir="auto"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            placeholder="Ask in natural language or enter exact keywords…"
            className="w-full bg-transparent text-sm text-foreground placeholder:text-muted-foreground focus:outline-none [unicode-bidi:plaintext]"
          />
          {query && (
            <button
              type="button"
              onClick={() => {
                setQuery("");
                setResponse(null);
                setSelectedHit(null);
                setPreview(null);
              }}
              className="rounded p-0.5 text-muted-foreground hover:text-foreground"
            >
              <X className="h-3.5 w-3.5" />
            </button>
          )}
        </div>
        <Button type="submit" disabled={!isTauri || searching || !query.trim()}>
          {searching ? "Searching…" : "Search"}
        </Button>
      </form>

      {/* Mode + Rerank + Filter controls */}
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex flex-wrap items-center gap-2">
          <div className="inline-flex rounded-md border border-border bg-muted p-0.5">
            {MODES.map((m) => (
              <button
                key={m.id}
                type="button"
                onClick={() => {
                  setMode(m.id);
                  if (query.trim()) void runSearch(m.id);
                }}
                className={`rounded px-2.5 py-1 text-xs font-medium transition-colors ${
                  mode === m.id
                    ? "bg-card text-foreground shadow-xs"
                    : "text-muted-foreground hover:text-foreground"
                }`}
              >
                {m.label}
              </button>
            ))}
          </div>

          <button
            type="button"
            onClick={() => setUseReranker((v) => !v)}
            title={
              facets?.reranker_available
                ? `Cross-encoder available (${facets.reranker_name})`
                : "No local reranker model cached yet"
            }
            className={`inline-flex items-center gap-1.5 rounded-md border px-2.5 py-1 text-xs font-medium transition-colors ${
              useReranker
                ? "border-primary bg-primary text-primary-foreground"
                : "border-border bg-card text-muted-foreground hover:text-foreground"
            }`}
          >
            <Sparkles className="h-3 w-3" />
            Rerank
          </button>

          <button
            type="button"
            onClick={() => setShowFilters((v) => !v)}
            className={`inline-flex items-center gap-1.5 rounded-md border px-2.5 py-1 text-xs font-medium transition-colors ${
              showFilters || activeFilterCount > 0
                ? "border-primary/60 bg-card text-foreground"
                : "border-border bg-card text-muted-foreground hover:text-foreground"
            }`}
          >
            <SlidersHorizontal className="h-3 w-3" />
            Filters{activeFilterCount > 0 ? ` (${activeFilterCount})` : ""}
          </button>
        </div>

        <label className="flex items-center gap-1.5 text-xs text-muted-foreground">
          Limit
          <select
            value={limit}
            onChange={(e) => setLimit(Number(e.target.value))}
            className="rounded-md border border-border bg-card px-2 py-1 text-xs text-foreground"
          >
            <option value={10}>10</option>
            <option value={20}>20</option>
            <option value={50}>50</option>
          </select>
        </label>
      </div>

      {/* Expandable filters */}
      {showFilters && (
        <div className="space-y-3 rounded-lg border border-border bg-card p-4 text-xs">
          <div className="grid grid-cols-1 gap-3 sm:grid-cols-3">
            <label className="space-y-1">
              <span className="text-muted-foreground">Folder</span>
              <select
                value={selectedFolder}
                onChange={(e) => setSelectedFolder(e.target.value)}
                className="w-full rounded-md border border-border bg-background px-2 py-1.5 text-xs text-foreground"
              >
                <option value="">All tracked folders</option>
                {(facets?.folders ?? []).map((f) => (
                  <option key={f.folder_id} value={f.folder_id}>
                    {f.display_name} ({f.doc_count})
                  </option>
                ))}
              </select>
            </label>
            <label className="space-y-1">
              <span className="text-muted-foreground">Modified from</span>
              <input
                type="date"
                value={dateFrom}
                onChange={(e) => setDateFrom(e.target.value)}
                className="w-full rounded-md border border-border bg-background px-2 py-1.5 text-xs text-foreground"
              />
            </label>
            <label className="space-y-1">
              <span className="text-muted-foreground">Modified to</span>
              <input
                type="date"
                value={dateTo}
                onChange={(e) => setDateTo(e.target.value)}
                className="w-full rounded-md border border-border bg-background px-2 py-1.5 text-xs text-foreground"
              />
            </label>
          </div>
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div className="flex flex-wrap items-center gap-1.5">
              <span className="mr-1 text-muted-foreground">File type:</span>
              {(facets?.file_exts ?? []).length === 0 ? (
                <span className="text-muted-foreground">No indexed files yet</span>
              ) : (
                (facets?.file_exts ?? []).map((item) => {
                  const active = selectedExts.includes(item.file_ext);
                  return (
                    <button
                      key={item.file_ext}
                      type="button"
                      onClick={() => toggleExt(item.file_ext)}
                      className={`rounded border px-2 py-0.5 font-mono text-[11px] transition-colors ${
                        active
                          ? "border-primary bg-primary text-primary-foreground"
                          : "border-border bg-background text-muted-foreground hover:text-foreground"
                      }`}
                    >
                      {item.file_ext} ({item.count})
                    </button>
                  );
                })
              )}
            </div>
            {activeFilterCount > 0 && (
              <button
                type="button"
                onClick={clearFilters}
                className="text-xs text-muted-foreground underline hover:text-foreground"
              >
                Clear filters
              </button>
            )}
          </div>
        </div>
      )}

      {error && (
        <div className="rounded-lg border border-destructive/30 bg-destructive/10 px-4 py-2.5 text-xs text-foreground">
          {error}
        </div>
      )}

      {response?.warnings && response.warnings.length > 0 && (
        <div className="rounded-lg border border-warning/30 bg-warning/10 px-4 py-2.5 text-xs text-foreground">
          {response.warnings.join(" · ")}
        </div>
      )}

      {/* Matching files strip (OS-style filename lookup, incl. empty_text PDFs) */}
      {response?.filename_matches && response.filename_matches.length > 0 && (
        <div className="rounded-lg border border-border bg-card p-3">
          <div className="mb-2 text-[11px] font-medium text-muted-foreground">
            Matching files ({response.filename_matches.length})
          </div>
          <div className="flex flex-wrap gap-2">
            {response.filename_matches.map((file) => (
              <div
                key={file.document_id}
                className="flex items-center gap-2 rounded-md border border-border bg-background px-2.5 py-1.5 text-xs"
              >
                <FileText className="h-3.5 w-3.5 shrink-0 text-muted-foreground" />
                <button
                  type="button"
                  onClick={() => void handleOpenFile(file.path)}
                  className="max-w-[220px] truncate font-medium text-foreground hover:underline"
                  dir="auto"
                  title={file.path}
                >
                  {file.filename}
                </button>
                <Badge variant={file.status === "empty_text" ? "warning" : "neutral"} className="text-[10px]">
                  {file.status === "empty_text" ? "no text" : file.file_ext}
                </Badge>
                <button
                  type="button"
                  onClick={() => void handleReveal(file.path)}
                  className="text-muted-foreground hover:text-foreground"
                  title="Reveal in File Explorer"
                >
                  <FolderOpen className="h-3.5 w-3.5" />
                </button>
              </div>
            ))}
          </div>
        </div>
      )}

      {/* Results + Preview split pane */}
      {!response ? (
        <div className="rounded-lg border border-dashed border-border px-6 py-12 text-center text-sm text-muted-foreground">
          Enter a query above to search across your indexed PDFs, DOCX files, Markdown, and notes.
        </div>
      ) : response.results.length === 0 ? (
        <div className="rounded-lg border border-dashed border-border px-6 py-8 text-center text-xs text-muted-foreground">
          No matching text chunks found for <strong>&ldquo;{response.query}&rdquo;</strong>.
        </div>
      ) : (
        <div className="grid grid-cols-1 gap-4 lg:grid-cols-12">
          {/* Result list */}
          <div className="space-y-2.5 lg:col-span-7">
            {response.results.map((hit) => {
              const isSelected = selectedHit?.chunk_id === hit.chunk_id;
              return (
                <div
                  key={hit.chunk_id}
                  onClick={() => handleSelectHit(hit)}
                  role="button"
                  tabIndex={0}
                  onKeyDown={(e) => {
                    if (e.key === "Enter" || e.key === " ") handleSelectHit(hit);
                  }}
                  className={`cursor-pointer rounded-lg border bg-card p-4 transition-colors ${
                    isSelected
                      ? "border-primary ring-1 ring-primary/20"
                      : "border-border hover:border-foreground/25"
                  }`}
                >
                  <div className="flex items-start justify-between gap-2">
                    <div className="min-w-0">
                      <div className="flex flex-wrap items-center gap-2">
                        <FileText className="h-3.5 w-3.5 shrink-0 text-muted-foreground" />
                        <span className="truncate text-sm font-medium text-foreground">
                          {hit.title || hit.filename}
                        </span>
                        <Badge variant="neutral" className="font-mono text-[10px]">
                          {hit.file_ext}
                        </Badge>
                        <Badge variant="neutral" className="text-[10px]">
                          {formatLocation(hit.location)}
                        </Badge>
                      </div>
                      <div
                        className="mt-0.5 truncate font-mono text-[11px] text-muted-foreground"
                        title={hit.path}
                      >
                        {hit.path}
                      </div>
                    </div>
                    <div className="shrink-0 text-right">
                      <div className="font-mono text-xs font-medium text-foreground">
                        {hit.score.toFixed(4)}
                      </div>
                      <div className="font-mono text-[10px] text-muted-foreground">
                        {formatBreakdown(hit.breakdown)}
                      </div>
                    </div>
                  </div>

                  <p
                    dir="auto"
                    className="mt-2.5 text-start text-xs leading-relaxed text-foreground/90 [unicode-bidi:plaintext]"
                  >
                    <HighlightedText text={hit.snippet} terms={highlightTerms} />
                  </p>

                  <div className="mt-3 flex flex-wrap items-center justify-between gap-2 text-[11px] text-muted-foreground">
                    <span>
                      Chunk #{hit.chunk_index} · Modified{" "}
                      {new Date(hit.modified_at).toLocaleDateString()}
                    </span>
                    <div className="flex items-center gap-1.5">
                      <button
                        type="button"
                        onClick={(e) => {
                          e.stopPropagation();
                          void handleOpenFile(hit.path, hit.location);
                        }}
                        className="inline-flex items-center gap-1 rounded border border-border px-2 py-0.5 text-[11px] text-foreground hover:bg-muted"
                      >
                        <ExternalLink className="h-3 w-3" />
                        {hit.location.page ? `Open p.${hit.location.page}` : "Open"}
                      </button>
                      <button
                        type="button"
                        onClick={(e) => {
                          e.stopPropagation();
                          void handleReveal(hit.path);
                        }}
                        className="inline-flex items-center gap-1 rounded border border-border px-2 py-0.5 text-[11px] text-muted-foreground hover:bg-muted hover:text-foreground"
                        title="Reveal in File Explorer"
                      >
                        <FolderOpen className="h-3 w-3" />
                      </button>
                    </div>
                  </div>
                </div>
              );
            })}
          </div>

          {/* Document Preview pane */}
          <div className="lg:col-span-5">
            <div className="sticky top-4 rounded-lg border border-border bg-card">
              <div className="flex items-start justify-between gap-2 border-b border-border p-4">
                <div className="min-w-0">
                  <div className="truncate text-sm font-medium text-foreground">
                    {selectedHit?.title || selectedHit?.filename || "Preview"}
                  </div>
                  <div className="mt-0.5 truncate font-mono text-[11px] text-muted-foreground">
                    {selectedHit ? formatLocation(selectedHit.location) : "Select a result"}
                  </div>
                </div>
                {selectedHit && (
                  <Button
                    variant="outline"
                    size="sm"
                    onClick={() => void handleOpenFile(selectedHit.path, selectedHit.location)}
                  >
                    <ExternalLink className="h-3.5 w-3.5" />
                    {selectedHit.location.page ? `Page ${selectedHit.location.page}` : "Open"}
                  </Button>
                )}
              </div>

              <div
                ref={previewScrollRef}
                className="max-h-[60vh] space-y-3 overflow-y-auto p-4 text-xs"
              >
                {!preview ? (
                  <div className="text-muted-foreground">Loading chunk preview…</div>
                ) : (
                  preview.chunks.map((chunk) => {
                    const isMatch = chunk.chunk_id === selectedHit?.chunk_id;
                    return (
                      <div
                        key={chunk.chunk_id}
                        ref={isMatch ? matchedChunkRef : null}
                        className={`rounded-md border p-3 leading-relaxed ${
                          isMatch
                            ? "border-primary/50 bg-primary/5 text-foreground"
                            : "border-border/70 bg-background/60 text-muted-foreground"
                        }`}
                      >
                        <div className="mb-1.5 flex items-center justify-between text-[10px] font-medium">
                          <span>
                            Chunk #{chunk.chunk_index} · {formatLocation(chunk.location)}
                          </span>
                          {isMatch && <Badge variant="success">Match</Badge>}
                        </div>
                        <div
                          dir="auto"
                          className="whitespace-pre-wrap break-words text-start [unicode-bidi:plaintext]"
                        >
                          {isMatch ? (
                            <HighlightedText text={chunk.text} terms={highlightTerms} />
                          ) : (
                            chunk.text
                          )}
                        </div>
                      </div>
                    );
                  })
                )}
              </div>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}

function formatLocation(loc: SourceLocation): string {
  if (loc.page) return `Page ${loc.page}`;
  if (loc.heading_path && loc.heading_path.length > 0) {
    return loc.heading_path.join(" › ");
  }
  if (loc.line_start) {
    return loc.line_end && loc.line_end !== loc.line_start
      ? `Lines ${loc.line_start}–${loc.line_end}`
      : `Line ${loc.line_start}`;
  }
  if (loc.para_start) {
    return `Para ${loc.para_start}`;
  }
  return "Text";
}

function formatBreakdown(breakdown: SearchResultItem["breakdown"]): string {
  const parts: string[] = [];
  if (breakdown.dense?.rank) parts.push(`D#${breakdown.dense.rank}`);
  if (breakdown.keyword?.rank) parts.push(`K#${breakdown.keyword.rank}`);
  if (breakdown.reranker) parts.push("RR");
  if (typeof breakdown.length_penalty?.factor === "number") {
    parts.push(`LP×${breakdown.length_penalty.factor.toFixed(2)}`);
  }
  return parts.join(" · ");
}

function HighlightedText({ text, terms }: { text: string; terms: string[] }) {
  if (terms.length === 0) return <>{text}</>;
  const escaped = terms
    .map((t) => t.replace(/[.*+?^${}()|[\]\\]/g, "\\$&"))
    .filter(Boolean);
  if (escaped.length === 0) return <>{text}</>;
  const regex = new RegExp(`(${escaped.join("|")})`, "gi");
  const lowerSet = new Set(terms.map((t) => t.toLowerCase()));
  const parts = text.split(regex);
  return (
    <>
      {parts.map((part, idx) =>
        lowerSet.has(part.toLowerCase()) ? (
          <mark key={idx} className="rounded-sm bg-warning/25 px-0.5 text-foreground">
            {part}
          </mark>
        ) : (
          <span key={idx}>{part}</span>
        ),
      )}
    </>
  );
}
