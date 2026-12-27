import { invoke } from "@tauri-apps/api/core";
import { listen, type UnlistenFn } from "@tauri-apps/api/event";
import type {
  ActivityEvent,
  ConsistencyReport,
  DocumentPreview,
  EngineEventPayload,
  FailedDocument,
  FolderOptions,
  HostEngineStatus,
  IndexedDocumentItem,
  IndexingProgress,
  ModelPreset,
  ModelStatus,
  OverviewSnapshot,
  PendingChangesResponse,
  PingResult,
  ReliabilityConfig,
  RetrievalConfig,
  SearchFacets,
  SearchFilters,
  SearchMode,
  SearchResponse,
  SourceLocation,
  StorageUsage,
  TrackedFolder,
} from "@/types/ipc";

export const ENGINE_EVENT_NAME = "lkde://event";

export function isTauriRuntime(): boolean {
  return typeof window !== "undefined" && "__TAURI_INTERNALS__" in window;
}

export const ipc = {
  getStatus: () => invoke<HostEngineStatus>("engine_get_status"),
  ping: () => invoke<PingResult>("engine_ping"),
  getOverview: () => invoke<OverviewSnapshot>("engine_get_overview"),
  getStorageUsage: () => invoke<StorageUsage>("engine_get_storage_usage"),
  getModelStatus: (modelId?: string) =>
    invoke<ModelStatus>("engine_get_model_status", { modelId }),
  restartEngine: () => invoke<Record<string, unknown>>("engine_restart"),

  // Phase 2: Folders
  listFolders: () =>
    invoke<{ folders: TrackedFolder[]; supported_extensions: string[] }>("folders_list"),
  addFolder: (params: {
    path: string;
    displayName?: string;
    extensions?: string[];
    excludeGlobs?: string[];
    options?: Partial<FolderOptions>;
  }) => invoke<{ folder: TrackedFolder }>("folders_add", params),
  updateFolder: (params: {
    folderId: string;
    displayName?: string;
    extensions?: string[];
    excludeGlobs?: string[];
    options?: Partial<FolderOptions>;
    isEnabled?: boolean;
  }) => invoke<{ folder: TrackedFolder }>("folders_update", params),
  removeFolder: (folderId: string) =>
    invoke<{ removed: boolean; folder_id: string }>("folders_remove", { folderId }),

  // Phase 2: Indexing Jobs
  startIndexing: (params?: { jobType?: "incremental" | "full_scan"; folderId?: string }) =>
    invoke<{ job_id: string; status: string }>("indexing_start", params ?? {}),
  pauseIndexing: () => invoke<{ job_id: string; status: string }>("indexing_pause"),
  resumeIndexing: () => invoke<{ job_id: string; status: string }>("indexing_resume"),
  cancelIndexing: () => invoke<{ job_id: string; status: string }>("indexing_cancel"),
  getIndexingStatus: () => invoke<IndexingProgress>("indexing_get_status"),
  listFailed: (limit = 100, offset = 0) =>
    invoke<{ total: number; items: FailedDocument[] }>("indexing_list_failed", {
      limit,
      offset,
    }),
  retryFailed: (documentIds?: string[]) =>
    invoke<{ job_id: string | null; status: string; retried?: number }>(
      "indexing_retry_failed",
      documentIds ? { documentIds } : {},
    ),

  // Phase 2: Documents & Activity
  listDocuments: (params?: {
    folderId?: string;
    status?: string;
    search?: string;
    limit?: number;
    offset?: number;
  }) => invoke<{ total: number; items: IndexedDocumentItem[] }>("documents_list", params ?? {}),
  listActivity: (limit = 30, offset = 0) =>
    invoke<{ items: ActivityEvent[] }>("documents_list_activity", { limit, offset }),
  reindexDocument: (documentId: string, forceSkipEncodingCheck = false) =>
    invoke<{ job_id: string; status: string; document_id: string }>("documents_reindex", {
      documentId,
      forceSkipEncodingCheck,
    }),
  reembedDocument: (documentId: string) =>
    invoke<{ job_id: string; status: string; document_id: string }>("documents_reembed", {
      documentId,
    }),
  unindexDocument: (documentId: string) =>
    invoke<{ unindexed: boolean; document_id: string }>("documents_unindex", { documentId }),
  reindexExcluded: () =>
    invoke<{ job_id: string | null; status: string; queued: number }>("documents_reindex_excluded"),

  // Phase 3: Model Management & Vector Storage
  listModelPresets: () =>
    invoke<{ active_preset_id: string; presets: ModelPreset[] }>("settings_list_model_presets"),
  setModelPreset: (presetId: string) =>
    invoke<{ model: ModelStatus }>("settings_set_model_preset", { presetId }),
  setModelDir: (localDir: string | null) =>
    invoke<{ model: ModelStatus }>("settings_set_model_dir", { localDir }),
  downloadModel: () =>
    invoke<{ started: boolean; model_id: string; local_dir: string }>("settings_download_model"),
  cancelModelDownload: () =>
    invoke<{ cancelling: boolean }>("settings_cancel_model_download"),
  rebuildVectorIndex: () =>
    invoke<{ job_id: string; status: string; total: number }>("storage_rebuild_index"),

  // Phase 4: Search & Retrieval Config
  searchQuery: (params: {
    query: string;
    mode?: SearchMode;
    useReranker?: boolean;
    limit?: number;
    filters?: SearchFilters;
  }) => invoke<SearchResponse>("search_query", params),
  getSearchFacets: () => invoke<SearchFacets>("search_get_facets"),
  getDocumentPreview: (documentId: string, chunkId?: string, windowSize = 6) =>
    invoke<DocumentPreview>("documents_get_preview", {
      documentId,
      chunkId,
      window: windowSize,
    }),
  getRetrievalConfig: () => invoke<{ config: RetrievalConfig }>("settings_get_retrieval_config"),
  updateRetrievalConfig: (config: Partial<RetrievalConfig>) =>
    invoke<{ config: RetrievalConfig }>("settings_update_retrieval_config", { config }),
  openDocument: (path: string, location?: SourceLocation) =>
    invoke<void>("os_open_document", { path, location }),
  revealPath: (path: string) => invoke<void>("os_reveal_path", { path }),

  // Phase 5: Reliability, Watcher & Consistency
  getPendingChanges: (limit = 50) =>
    invoke<PendingChangesResponse>("watcher_get_pending_changes", { limit }),
  acknowledgeChanges: (updateIndex = false) =>
    invoke<{ acknowledged: number; job: { job_id: string; status: string } | null }>(
      "watcher_acknowledge_changes",
      { updateIndex },
    ),
  runConsistencyCheck: () =>
    invoke<{
      created: number;
      modified: number;
      renamed: number;
      deleted: number;
      unchanged: number;
      pending_total: number;
    }>("watcher_run_consistency_check"),
  verifyStorageConsistency: (repair = false) =>
    invoke<ConsistencyReport>("storage_verify_consistency", { repair }),
  getReliabilityConfig: () =>
    invoke<{ config: ReliabilityConfig; watcher_running: boolean }>(
      "settings_get_reliability_config",
    ),
  updateReliabilityConfig: (config: Partial<ReliabilityConfig>) =>
    invoke<{ config: ReliabilityConfig; watcher_running: boolean }>(
      "settings_update_reliability_config",
      { config },
    ),

  onEngineEvent: (handler: (event: EngineEventPayload) => void): Promise<UnlistenFn> =>
    listen<EngineEventPayload>(ENGINE_EVENT_NAME, (evt) => handler(evt.payload)),
};
