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
  vector_count?: number;
  collection?: string;
}

export interface ModelPreset {
  preset_id: string;
  label: string;
  repo_id: string;
  backend: "onnx" | "sentence-transformers" | string;
  dimension: number;
  pooling: string;
  approx_size_mb: number;
  languages: string;
  notes: string;
  profile_id: string;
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
  preset_id?: string;
  label?: string;
  backend?: string;
  profile_id?: string;
  dimension?: number;
  approx_size_mb?: number;
  languages?: string;
  notes?: string;
}

export interface ModelLoadProgress {
  state: string;
  model_id?: string;
  local_dir?: string;
  downloaded_bytes?: number;
  total_bytes?: number;
  percent?: number;
  current_file?: string | null;
  message?: string;
}

export interface OverviewStats {
  tracked_folders: number;
  indexed_documents: number;
  embedded_documents?: number;
  total_chunks: number;
  failed_documents: number;
  pending_changes: number;
  last_sync_at: string | null;
}

export interface ActivityEvent {
  event_id: number;
  document_id: string | null;
  folder_id: string | null;
  event_type: string;
  path: string;
  old_path: string | null;
  details: Record<string, unknown>;
  created_at: string;
}

export interface FolderOptions {
  max_file_size_mb: number;
  follow_symlinks: boolean;
  chunk_size: number;
  chunk_overlap: number;
}

export interface TrackedFolder {
  folder_id: string;
  path: string;
  display_name: string;
  extensions: string[];
  exclude_globs: string[];
  options: FolderOptions;
  is_enabled: boolean;
  last_scan_at: string | null;
  created_at: string;
  updated_at: string;
  stats?: {
    indexed_documents: number;
    failed_documents: number;
    pending_documents: number;
    total_chunks: number;
  };
}

export interface IndexingProgress {
  job_id: string | null;
  job_type: string | null;
  status: string;
  processed: number;
  total: number;
  succeeded: number;
  failed: number;
  skipped: number;
  current_file: string | null;
  current_stage: string | null;
  docs_per_min: number;
  latest_job?: Record<string, unknown>;
}

export interface FailedDocument {
  document_id: string;
  folder_id: string;
  path: string;
  filename: string;
  file_ext: string;
  status: string;
  error_code: string | null;
  error_message: string | null;
  retry_count: number;
  updated_at: string;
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
  model_presets?: ModelPreset[];
  indexing: IndexingProgress;
  supported_extensions: string[];
  recent_activity: ActivityEvent[];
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
