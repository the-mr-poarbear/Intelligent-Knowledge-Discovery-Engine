export interface EnginePaths {
  root: string;
  db_dir: string;
  qdrant_dir: string;
  models_dir: string;
  logs_dir: string;
  sqlite_path: string;
  log_path: string;
}

export interface StorageUsage {
  sqlite_bytes: number;
  qdrant_bytes: number;
  models_bytes: number;
  logs_bytes: number;
  total_bytes: number;
}

export interface ModelStatus {
  model_id: string;
  library: string;
  local_dir: string;
  is_cached: boolean;
  is_loaded: boolean;
  device: string;
  offline_only: boolean;
  size_bytes: number;
}

export interface OverviewStats {
  tracked_folders: number;
  indexed_documents: number;
  total_chunks: number;
  failed_documents: number;
  pending_changes: number;
  last_sync_at: string | null;
}

export interface OverviewSnapshot {
  engine_state: string;
  engine_version: string;
  phase: number;
  pid: number;
  uptime_ms: number;
  memory_mb: number;
  paths: EnginePaths;
  stats: OverviewStats;
  storage: StorageUsage;
  model: ModelStatus;
  recent_activity: Array<{
    event_id: number;
    event_type: string;
    path: string;
    created_at: string;
  }>;
}

export interface PingResult {
  ok: boolean;
  state: string;
  initialized: boolean;
  pid: number;
  uptime_ms: number;
  memory_mb: number;
  python_version: string;
}

export interface HostEngineStatus {
  state: string;
  pid: number | null;
  python_executable: string | null;
  engine_dir: string | null;
  engine_version: string | null;
  protocol_version: string | null;
  last_error: string | null;
}

export interface EngineEventPayload {
  method: string;
  params: Record<string, unknown>;
}

export type NavSection = "overview" | "indexing" | "search" | "settings";
