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
  empty_text_documents?: number;
  embedded_documents?: number;
  total_chunks: number;
  failed_documents: number;
  pending_changes: number;
  last_sync_at: string | null;
}

export interface IndexedDocumentItem {
  document_id: string;
  folder_id: string;
  path: string;
  filename: string;
  file_ext: string;
  file_size: number;
  title: string | null;
  page_count: number | null;
  status: string;
  chunk_count: number;
  parser_name: string | null;
  embedding_profile: string | null;
  error_code: string | null;
  error_message: string | null;
  indexed_at: string | null;
  updated_at: string;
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
  watcher_running?: boolean;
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

export type SearchMode = "hybrid" | "dense" | "keyword";

export interface SourceLocation {
  type: string;
  page?: number;
  heading_path?: string[];
  line_start?: number;
  line_end?: number;
  para_start?: number;
  para_end?: number;
  char_start?: number;
  char_end?: number;
}

export interface SearchFilters {
  folder_ids?: string[];
  file_exts?: string[];
  modified_after_ts?: number | null;
  modified_before_ts?: number | null;
}

export interface SearchResultItem {
  chunk_id: string;
  document_id: string;
  folder_id: string;
  filename: string;
  title: string | null;
  path: string;
  file_ext: string;
  chunk_index: number;
  snippet: string;
  text: string;
  score: number;
  rank: number;
  location: SourceLocation;
  metadata: Record<string, unknown>;
  modified_at: string;
  breakdown: Record<
    string,
    { rank?: number; score?: number; rrf?: number; logit?: number; char_count?: number; factor?: number }
  >;
}

export interface FilenameMatchItem {
  document_id: string;
  folder_id: string;
  filename: string;
  title: string | null;
  path: string;
  file_ext: string;
  status: string;
  chunk_count: number;
  page_count: number | null;
  modified_at: string;
}

export interface SearchResponse {
  query_id: string;
  query: string;
  mode: SearchMode;
  reranked: boolean;
  results: SearchResultItem[];
  filename_matches?: FilenameMatchItem[];
  total_candidates: number;
  latency_ms: {
    embed: number;
    dense: number;
    keyword: number;
    fusion: number;
    rerank: number;
    format: number;
    total: number;
  };
  warnings: string[];
}

export interface SearchFacets {
  folders: Array<{ folder_id: string; display_name: string; path: string; doc_count: number }>;
  file_exts: Array<{ file_ext: string; count: number }>;
  min_modified_ts: number | null;
  max_modified_ts: number | null;
  reranker_available: boolean;
  reranker_name: string;
  embedder_available: boolean;
}

export interface DocumentPreview {
  document: {
    document_id: string;
    filename: string;
    path: string;
    file_ext: string;
    title: string | null;
    page_count: number | null;
    chunk_count: number;
    mtime_ns: number;
  };
  chunks: Array<{
    chunk_id: string;
    chunk_index: number;
    text: string;
    token_count: number;
    char_count: number;
    location: SourceLocation;
    metadata: Record<string, unknown>;
  }>;
}

export interface RetrievalConfig {
  default_mode: SearchMode;
  rrf_k: number;
  dense_weight: number;
  keyword_weight: number;
  use_reranker: boolean;
  candidate_multiplier: number;
  short_chunk_penalty_enabled?: boolean;
  short_chunk_min_chars?: number;
  short_chunk_penalty_floor?: number;
  short_chunk_penalty_alpha?: number;
}

export interface ReliabilityConfig {
  watch_enabled: boolean;
  startup_check_enabled: boolean;
  debounce_seconds: number;
}

export interface PendingChangesResponse {
  total: number;
  items: ActivityEvent[];
  watcher_running: boolean;
}

export interface ConsistencyReport {
  collection: string;
  active_documents: number;
  qdrant_vectors: number;
  orphan_vectors: number;
  uncommitted_chunks: number;
  missing_embeddings: number;
  healthy: boolean;
  repaired: boolean;
  repaired_vectors: number;
  repaired_chunks: number;
}

// --- Phase 6: Evaluation & Benchmarks ---

export type EvalMode = "keyword" | "dense" | "hybrid" | "hybrid_rerank";
export type EvalRelevanceMode = "strict" | "discovery";

export interface EvalDataset {
  dataset_id: string;
  name: string;
  source: "miracl-fa" | "custom" | string;
  folder_path: string | null;
  folder_id: string | null;
  query_count: number;
  doc_count: number;
  run_count: number;
  metadata: {
    split?: string;
    format_counts?: Record<string, number>;
    pdf_backend?: string;
    manifest_path?: string;
    [key: string]: unknown;
  };
  created_at: string;
  updated_at: string;
}

export interface EvalQueryEntry {
  query_id: string;
  query_text: string;
  positive_count: number;
  related_count: number;
  qrels: Array<{ doc_ref: string; relevance: number }>;
}

export interface EvalRun {
  run_id: string;
  dataset_id: string;
  dataset_name: string;
  label: string;
  mode: EvalMode;
  relevance_mode: EvalRelevanceMode;
  k: number;
  config: Record<string, unknown>;
  metrics: {
    recall_at_k: number;
    precision_at_k: number;
    mrr: number;
    ndcg_at_k: number;
    evaluated_queries: number;
    skipped_queries: number;
    missing_docs: number;
    warnings?: string[];
  };
  perf: {
    latency_p50_ms: number;
    latency_p95_ms: number;
    latency_avg_ms: number;
    embed_avg_ms: number;
    memory_mb: number;
    sqlite_bytes: number;
    qdrant_bytes: number;
    indexing_docs_per_min: number | null;
  };
  created_at: string;
}

export interface EvalQueryResult {
  query_id: string;
  query_text: string;
  recall: number;
  precision: number;
  rr: number;
  ndcg: number;
  latency_ms: number;
  hits: Array<{ doc_ref: string; score: number; rel: number }>;
}

export interface EvalDownloadProgress {
  state: string;
  phase?: string;
  percent?: number;
  shard?: number;
  total_shards?: number;
  found_docs?: number;
  total_docs?: number;
  downloaded_bytes?: number;
  format_counts?: Record<string, number>;
  dataset?: EvalDataset;
  message?: string;
}
