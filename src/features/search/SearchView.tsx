import { Search } from "lucide-react";
import { Badge } from "@/components/ui/badge";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";

export function SearchView() {
  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-xl font-semibold tracking-tight text-foreground">Search</h1>
        <p className="mt-1 text-sm text-muted-foreground">
          Query your local documents using hybrid semantic and keyword retrieval.
        </p>
      </div>

      <div className="flex items-center gap-2.5 rounded-lg border border-border bg-card px-3.5 py-2.5 text-sm text-muted-foreground">
        <Search className="h-4 w-4 shrink-0" />
        <input
          type="text"
          disabled
          placeholder="Search will be enabled after Phase 3 (embeddings) and Phase 4 (retrieval)…"
          className="w-full bg-transparent text-sm text-foreground placeholder:text-muted-foreground focus:outline-none disabled:cursor-not-allowed"
        />
        <Badge variant="neutral">Phase 4</Badge>
      </div>

      <Card>
        <CardHeader>
          <CardTitle>Hybrid Retrieval Pipeline</CardTitle>
          <CardDescription>
            Dense BGE-M3 vectors (Qdrant) + BM25 keyword search (SQLite FTS5) merged via
            Reciprocal Rank Fusion, with optional cross-encoder reranking.
          </CardDescription>
        </CardHeader>
        <CardContent>
          <div className="rounded-md border border-dashed border-border px-4 py-10 text-center text-sm text-muted-foreground">
            Ranked results, folder/type/date filters, chunk previews, and jump-to-page document
            opening will appear here in Phase 4.
          </div>
        </CardContent>
      </Card>
    </div>
  );
}
