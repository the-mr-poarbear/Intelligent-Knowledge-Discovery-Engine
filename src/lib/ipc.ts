import { invoke } from "@tauri-apps/api/core";
import { listen, type UnlistenFn } from "@tauri-apps/api/event";
import type {
  ActivityEvent,
  EngineEventPayload,
  FailedDocument,
  FolderOptions,
  HostEngineStatus,
  IndexingProgress,
  ModelPreset,
  ModelStatus,
  OverviewSnapshot,
  PingResult,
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
  listActivity: (limit = 30, offset = 0) =>
    invoke<{ items: ActivityEvent[] }>("documents_list_activity", { limit, offset }),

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

  onEngineEvent: (handler: (event: EngineEventPayload) => void): Promise<UnlistenFn> =>
    listen<EngineEventPayload>(ENGINE_EVENT_NAME, (evt) => handler(evt.payload)),
};
