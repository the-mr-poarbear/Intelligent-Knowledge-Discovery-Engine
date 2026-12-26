import { invoke } from "@tauri-apps/api/core";
import { listen, type UnlistenFn } from "@tauri-apps/api/event";
import type {
  EngineEventPayload,
  HostEngineStatus,
  ModelStatus,
  OverviewSnapshot,
  PingResult,
  StorageUsage,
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
  onEngineEvent: (handler: (event: EngineEventPayload) => void): Promise<UnlistenFn> =>
    listen<EngineEventPayload>(ENGINE_EVENT_NAME, (evt) => handler(evt.payload)),
};
