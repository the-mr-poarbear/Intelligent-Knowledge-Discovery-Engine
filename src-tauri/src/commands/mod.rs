//! Thin typed Tauri commands delegating to the Python sidecar over stdio IPC.

use serde_json::{json, Value};
use tauri::{AppHandle, State};

use crate::sidecar::manager::HostEngineStatus;
use crate::state::AppState;

#[tauri::command]
pub async fn engine_get_status(state: State<'_, AppState>) -> Result<HostEngineStatus, String> {
    Ok(state.sidecar.status().await)
}

#[tauri::command]
pub async fn engine_ping(state: State<'_, AppState>) -> Result<Value, String> {
    state
        .sidecar
        .call("system.ping", json!({}))
        .await
        .map_err(|e| e.to_string())
}

#[tauri::command]
pub async fn engine_get_overview(state: State<'_, AppState>) -> Result<Value, String> {
    state
        .sidecar
        .call("system.get_overview", json!({}))
        .await
        .map_err(|e| e.to_string())
}

#[tauri::command]
pub async fn engine_get_storage_usage(state: State<'_, AppState>) -> Result<Value, String> {
    state
        .sidecar
        .call("storage.get_usage", json!({}))
        .await
        .map_err(|e| e.to_string())
}

#[tauri::command]
pub async fn engine_get_model_status(
    state: State<'_, AppState>,
    model_id: Option<String>,
) -> Result<Value, String> {
    let params = match model_id {
        Some(id) => json!({ "model_id": id }),
        None => json!({}),
    };
    state
        .sidecar
        .call("settings.get_model_status", params)
        .await
        .map_err(|e| e.to_string())
}

#[tauri::command]
pub async fn engine_restart(app: AppHandle, state: State<'_, AppState>) -> Result<Value, String> {
    state
        .sidecar
        .start(&app)
        .await
        .map_err(|e| e.to_string())
}
