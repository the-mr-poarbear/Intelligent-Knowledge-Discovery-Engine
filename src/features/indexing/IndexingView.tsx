import { FolderPlus } from "lucide-react";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";

export function IndexingView() {
  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-start justify-between gap-4">
        <div>
          <h1 className="text-xl font-semibold tracking-tight text-foreground">Indexing</h1>
          <p className="mt-1 text-sm text-muted-foreground">
            Track local folders, control indexing jobs, and inspect failed files.
          </p>
        </div>
        <Button disabled title="Enabled in Phase 2">
          <FolderPlus className="h-4 w-4" />
          Add folder
        </Button>
      </div>

      <Card>
        <CardHeader>
          <div className="flex items-center justify-between">
            <CardTitle>Tracked Folders</CardTitle>
            <Badge variant="neutral">Phase 2</Badge>
          </div>
          <CardDescription>
            Content-hashed file discovery with PyMuPDF, DOCX, Markdown, and TXT parsers plus
            atomic versioned SQLite persistence.
          </CardDescription>
        </CardHeader>
        <CardContent>
          <div className="rounded-md border border-dashed border-border px-4 py-10 text-center text-sm text-muted-foreground">
            No folders tracked yet. Folder selection, extension filtering, job controls
            (start/pause/resume/cancel), and failed-file retries will land in Phase 2.
          </div>
        </CardContent>
      </Card>
    </div>
  );
}
