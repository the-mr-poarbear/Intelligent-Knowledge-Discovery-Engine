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

// --- Phase 2: Folders ---

#[tauri::command]
pub async fn folders_list(state: State<'_, AppState>) -> Result<Value, String> {
    state
        .sidecar
        .call("folders.list", json!({}))
        .await
        .map_err(|e| e.to_string())
}

#[tauri::command]
pub async fn folders_add(
    state: State<'_, AppState>,
    path: String,
    display_name: Option<String>,
    extensions: Option<Vec<String>>,
    exclude_globs: Option<Vec<String>>,
    options: Option<Value>,
) -> Result<Value, String> {
    let mut params = json!({ "path": path });
    if let Some(v) = display_name {
        params["display_name"] = json!(v);
    }
    if let Some(v) = extensions {
        params["extensions"] = json!(v);
    }
    if let Some(v) = exclude_globs {
        params["exclude_globs"] = json!(v);
    }
    if let Some(v) = options {
        params["options"] = v;
    }
    state
        .sidecar
        .call("folders.add", params)
        .await
        .map_err(|e| e.to_string())
}

#[tauri::command]
pub async fn folders_update(
    state: State<'_, AppState>,
    folder_id: String,
    display_name: Option<String>,
    extensions: Option<Vec<String>>,
    exclude_globs: Option<Vec<String>>,
    options: Option<Value>,
    is_enabled: Option<bool>,
) -> Result<Value, String> {
    let mut params = json!({ "folder_id": folder_id });
    if let Some(v) = display_name {
        params["display_name"] = json!(v);
    }
    if let Some(v) = extensions {
        params["extensions"] = json!(v);
    }
    if let Some(v) = exclude_globs {
        params["exclude_globs"] = json!(v);
    }
    if let Some(v) = options {
        params["options"] = v;
    }
    if let Some(v) = is_enabled {
        params["is_enabled"] = json!(v);
    }
    state
        .sidecar
        .call("folders.update", params)
        .await
        .map_err(|e| e.to_string())
}

#[tauri::command]
pub async fn folders_remove(
    state: State<'_, AppState>,
    folder_id: String,
) -> Result<Value, String> {
    state
        .sidecar
        .call("folders.remove", json!({ "folder_id": folder_id }))
        .await
        .map_err(|e| e.to_string())
}

// --- Phase 2: Indexing Jobs ---

#[tauri::command]
pub async fn indexing_start(
    state: State<'_, AppState>,
    job_type: Option<String>,
    folder_id: Option<String>,
) -> Result<Value, String> {
    let mut params = json!({ "job_type": job_type.unwrap_or_else(|| "incremental".into()) });
    if let Some(id) = folder_id {
        params["folder_id"] = json!(id);
    }
    state
        .sidecar
        .call("indexing.start", params)
        .await
        .map_err(|e| e.to_string())
}

#[tauri::command]
pub async fn indexing_pause(state: State<'_, AppState>) -> Result<Value, String> {
    state
        .sidecar
        .call("indexing.pause", json!({}))
        .await
        .map_err(|e| e.to_string())
}

#[tauri::command]
pub async fn indexing_resume(state: State<'_, AppState>) -> Result<Value, String> {
    state
        .sidecar
        .call("indexing.resume", json!({}))
        .await
        .map_err(|e| e.to_string())
}

#[tauri::command]
pub async fn indexing_cancel(state: State<'_, AppState>) -> Result<Value, String> {
    state
        .sidecar
        .call("indexing.cancel", json!({}))
        .await
        .map_err(|e| e.to_string())
}

#[tauri::command]
pub async fn indexing_get_status(state: State<'_, AppState>) -> Result<Value, String> {
    state
        .sidecar
        .call("indexing.get_status", json!({}))
        .await
        .map_err(|e| e.to_string())
}

#[tauri::command]
pub async fn indexing_list_failed(
    state: State<'_, AppState>,
    limit: Option<u32>,
    offset: Option<u32>,
) -> Result<Value, String> {
    state
        .sidecar
        .call(
            "indexing.list_failed",
            json!({ "limit": limit.unwrap_or(100), "offset": offset.unwrap_or(0) }),
        )
        .await
        .map_err(|e| e.to_string())
}

#[tauri::command]
pub async fn indexing_retry_failed(
    state: State<'_, AppState>,
    document_ids: Option<Vec<String>>,
) -> Result<Value, String> {
    let params = match document_ids {
        Some(ids) => json!({ "document_ids": ids }),
        None => json!({}),
    };
    state
        .sidecar
        .call("indexing.retry_failed", params)
        .await
        .map_err(|e| e.to_string())
}

// --- Phase 2: Documents & Activity ---

#[tauri::command]
pub async fn documents_list(
    state: State<'_, AppState>,
    folder_id: Option<String>,
    status: Option<String>,
    search: Option<String>,
    limit: Option<u32>,
    offset: Option<u32>,
) -> Result<Value, String> {
    let mut params = json!({
        "limit": limit.unwrap_or(200),
        "offset": offset.unwrap_or(0),
    });
    if let Some(v) = folder_id {
        params["folder_id"] = json!(v);
    }
    if let Some(v) = status {
        params["status"] = json!(v);
    }
    if let Some(v) = search {
        params["search"] = json!(v);
    }
    state
        .sidecar
        .call("documents.list", params)
        .await
        .map_err(|e| e.to_string())
}

#[tauri::command]
pub async fn documents_list_activity(
    state: State<'_, AppState>,
    limit: Option<u32>,
    offset: Option<u32>,
) -> Result<Value, String> {
    state
        .sidecar
        .call(
            "documents.list_activity",
            json!({ "limit": limit.unwrap_or(30), "offset": offset.unwrap_or(0) }),
        )
        .await
        .map_err(|e| e.to_string())
}

#[tauri::command]
pub async fn documents_get_preview(
    state: State<'_, AppState>,
    document_id: String,
    chunk_id: Option<String>,
    window: Option<u32>,
) -> Result<Value, String> {
    let mut params = json!({
        "document_id": document_id,
        "window": window.unwrap_or(6),
    });
    if let Some(cid) = chunk_id {
        params["chunk_id"] = json!(cid);
    }
    state
        .sidecar
        .call("documents.get_preview", params)
        .await
        .map_err(|e| e.to_string())
}

#[tauri::command]
pub async fn documents_reindex(
    state: State<'_, AppState>,
    document_id: String,
    force_skip_encoding_check: Option<bool>,
) -> Result<Value, String> {
    state
        .sidecar
        .call(
            "documents.reindex",
            json!({
                "document_id": document_id,
                "force_skip_encoding_check": force_skip_encoding_check.unwrap_or(false),
            }),
        )
        .await
        .map_err(|e| e.to_string())
}

#[tauri::command]
pub async fn documents_reembed(
    state: State<'_, AppState>,
    document_id: String,
) -> Result<Value, String> {
    state
        .sidecar
        .call("documents.reembed", json!({ "document_id": document_id }))
        .await
        .map_err(|e| e.to_string())
}

#[tauri::command]
pub async fn documents_unindex(
    state: State<'_, AppState>,
    document_id: String,
) -> Result<Value, String> {
    state
        .sidecar
        .call("documents.unindex", json!({ "document_id": document_id }))
        .await
        .map_err(|e| e.to_string())
}

#[tauri::command]
pub async fn documents_reindex_excluded(state: State<'_, AppState>) -> Result<Value, String> {
    state
        .sidecar
        .call("documents.reindex_excluded", json!({}))
        .await
        .map_err(|e| e.to_string())
}

// --- Phase 3: Model Management & Vector Storage ---

#[tauri::command]
pub async fn settings_list_model_presets(state: State<'_, AppState>) -> Result<Value, String> {
    state
        .sidecar
        .call("settings.list_model_presets", json!({}))
        .await
        .map_err(|e| e.to_string())
}

#[tauri::command]
pub async fn settings_set_model_preset(
    state: State<'_, AppState>,
    preset_id: String,
) -> Result<Value, String> {
    state
        .sidecar
        .call("settings.set_model_preset", json!({ "preset_id": preset_id }))
        .await
        .map_err(|e| e.to_string())
}

#[tauri::command]
pub async fn settings_set_model_dir(
    state: State<'_, AppState>,
    local_dir: Option<String>,
) -> Result<Value, String> {
    state
        .sidecar
        .call("settings.set_model_dir", json!({ "local_dir": local_dir }))
        .await
        .map_err(|e| e.to_string())
}

#[tauri::command]
pub async fn settings_download_model(state: State<'_, AppState>) -> Result<Value, String> {
    state
        .sidecar
        .call("settings.download_model", json!({}))
        .await
        .map_err(|e| e.to_string())
}

#[tauri::command]
pub async fn settings_cancel_model_download(state: State<'_, AppState>) -> Result<Value, String> {
    state
        .sidecar
        .call("settings.cancel_model_download", json!({}))
        .await
        .map_err(|e| e.to_string())
}

#[tauri::command]
pub async fn storage_rebuild_index(state: State<'_, AppState>) -> Result<Value, String> {
    state
        .sidecar
        .call("storage.rebuild_index", json!({}))
        .await
        .map_err(|e| e.to_string())
}

// --- Phase 4: Search & Retrieval Config ---

#[tauri::command]
pub async fn search_query(
    state: State<'_, AppState>,
    query: String,
    mode: Option<String>,
    use_reranker: Option<bool>,
    limit: Option<u32>,
    filters: Option<Value>,
) -> Result<Value, String> {
    let mut params = json!({
        "query": query,
        "limit": limit.unwrap_or(20),
    });
    if let Some(m) = mode {
        params["mode"] = json!(m);
    }
    if let Some(r) = use_reranker {
        params["use_reranker"] = json!(r);
    }
    if let Some(f) = filters {
        params["filters"] = f;
    }
    state
        .sidecar
        .call("search.query", params)
        .await
        .map_err(|e| e.to_string())
}

#[tauri::command]
pub async fn search_get_facets(state: State<'_, AppState>) -> Result<Value, String> {
    state
        .sidecar
        .call("search.get_facets", json!({}))
        .await
        .map_err(|e| e.to_string())
}

#[tauri::command]
pub async fn settings_get_retrieval_config(state: State<'_, AppState>) -> Result<Value, String> {
    state
        .sidecar
        .call("settings.get_retrieval_config", json!({}))
        .await
        .map_err(|e| e.to_string())
}

#[tauri::command]
pub async fn settings_update_retrieval_config(
    state: State<'_, AppState>,
    config: Value,
) -> Result<Value, String> {
    state
        .sidecar
        .call("settings.update_retrieval_config", config)
        .await
        .map_err(|e| e.to_string())
}

#[tauri::command]
pub fn os_open_document(
    app: AppHandle,
    path: String,
    location: Option<Value>,
) -> Result<(), String> {
    crate::os::opener::open_document(&app, &path, location.as_ref())
}

#[tauri::command]
pub fn os_reveal_path(app: AppHandle, path: String) -> Result<(), String> {
    crate::os::opener::reveal_path(&app, &path)
}

// --- Phase 5: Reliability, Watcher & Consistency ---

#[tauri::command]
pub async fn watcher_get_pending_changes(
    state: State<'_, AppState>,
    limit: Option<u32>,
) -> Result<Value, String> {
    state
        .sidecar
        .call("watcher.get_pending_changes", json!({ "limit": limit.unwrap_or(50) }))
        .await
        .map_err(|e| e.to_string())
}

#[tauri::command]
pub async fn watcher_acknowledge_changes(
    state: State<'_, AppState>,
    update_index: Option<bool>,
) -> Result<Value, String> {
    state
        .sidecar
        .call(
            "watcher.acknowledge_changes",
            json!({ "update_index": update_index.unwrap_or(false) }),
        )
        .await
        .map_err(|e| e.to_string())
}

#[tauri::command]
pub async fn watcher_run_consistency_check(state: State<'_, AppState>) -> Result<Value, String> {
    state
        .sidecar
        .call("watcher.run_consistency_check", json!({}))
        .await
        .map_err(|e| e.to_string())
}

#[tauri::command]
pub async fn storage_verify_consistency(
    state: State<'_, AppState>,
    repair: Option<bool>,
) -> Result<Value, String> {
    state
        .sidecar
        .call("storage.verify_consistency", json!({ "repair": repair.unwrap_or(false) }))
        .await
        .map_err(|e| e.to_string())
}

#[tauri::command]
pub async fn settings_get_reliability_config(state: State<'_, AppState>) -> Result<Value, String> {
    state
        .sidecar
        .call("settings.get_reliability_config", json!({}))
        .await
        .map_err(|e| e.to_string())
}

#[tauri::command]
pub async fn settings_update_reliability_config(
    state: State<'_, AppState>,
    config: Value,
) -> Result<Value, String> {
    state
        .sidecar
        .call("settings.update_reliability_config", config)
        .await
        .map_err(|e| e.to_string())
}

// --- Phase 6: Evaluation & Benchmarks ---

#[tauri::command]
pub async fn eval_list_datasets(state: State<'_, AppState>) -> Result<Value, String> {
    state
        .sidecar
        .call("eval.list_datasets", json!({}))
        .await
        .map_err(|e| e.to_string())
}

#[tauri::command]
pub async fn eval_create_dataset(
    state: State<'_, AppState>,
    name: String,
) -> Result<Value, String> {
    state
        .sidecar
        .call("eval.create_dataset", json!({ "name": name }))
        .await
        .map_err(|e| e.to_string())
}

#[tauri::command]
pub async fn eval_delete_dataset(
    state: State<'_, AppState>,
    dataset_id: String,
) -> Result<Value, String> {
    state
        .sidecar
        .call("eval.delete_dataset", json!({ "dataset_id": dataset_id }))
        .await
        .map_err(|e| e.to_string())
}

#[tauri::command]
pub async fn eval_get_dataset(
    state: State<'_, AppState>,
    dataset_id: String,
) -> Result<Value, String> {
    state
        .sidecar
        .call("eval.get_dataset", json!({ "dataset_id": dataset_id }))
        .await
        .map_err(|e| e.to_string())
}

#[tauri::command]
pub async fn eval_add_query(
    state: State<'_, AppState>,
    dataset_id: String,
    query_text: String,
    relevant_doc_refs: Value,
    query_id: Option<String>,
) -> Result<Value, String> {
    state
        .sidecar
        .call(
            "eval.add_query",
            json!({
                "dataset_id": dataset_id,
                "query_text": query_text,
                "relevant_doc_refs": relevant_doc_refs,
                "query_id": query_id,
            }),
        )
        .await
        .map_err(|e| e.to_string())
}

#[tauri::command]
pub async fn eval_delete_query(
    state: State<'_, AppState>,
    dataset_id: String,
    query_id: String,
) -> Result<Value, String> {
    state
        .sidecar
        .call(
            "eval.delete_query",
            json!({ "dataset_id": dataset_id, "query_id": query_id }),
        )
        .await
        .map_err(|e| e.to_string())
}

#[tauri::command]
pub async fn eval_download_miracl(
    state: State<'_, AppState>,
    folder_path: String,
    max_queries: Option<u32>,
    name: Option<String>,
) -> Result<Value, String> {
    state
        .sidecar
        .call(
            "eval.download_miracl",
            json!({
                "folder_path": folder_path,
                "max_queries": max_queries.unwrap_or(50),
                "name": name,
            }),
        )
        .await
        .map_err(|e| e.to_string())
}

#[tauri::command]
pub async fn eval_cancel_download(state: State<'_, AppState>) -> Result<Value, String> {
    state
        .sidecar
        .call("eval.cancel_download", json!({}))
        .await
        .map_err(|e| e.to_string())
}

#[tauri::command]
pub async fn eval_import_manifest(
    state: State<'_, AppState>,
    folder_path: String,
    name: Option<String>,
) -> Result<Value, String> {
    state
        .sidecar
        .call(
            "eval.import_manifest",
            json!({ "folder_path": folder_path, "name": name }),
        )
        .await
        .map_err(|e| e.to_string())
}

#[tauri::command]
pub async fn eval_run_comparison(
    state: State<'_, AppState>,
    dataset_id: String,
    modes: Option<Vec<String>>,
    k: Option<u32>,
    relevance_mode: Option<String>,
    short_chunk_penalty_enabled: Option<bool>,
    label_prefix: Option<String>,
) -> Result<Value, String> {
    state
        .sidecar
        .call(
            "eval.run_comparison",
            json!({
                "dataset_id": dataset_id,
                "modes": modes,
                "k": k.unwrap_or(10),
                "relevance_mode": relevance_mode.unwrap_or_else(|| "strict".to_string()),
                "short_chunk_penalty_enabled": short_chunk_penalty_enabled,
                "label_prefix": label_prefix,
            }),
        )
        .await
        .map_err(|e| e.to_string())
}

#[tauri::command]
pub async fn eval_list_runs(
    state: State<'_, AppState>,
    dataset_id: Option<String>,
    limit: Option<u32>,
) -> Result<Value, String> {
    state
        .sidecar
        .call(
            "eval.list_runs",
            json!({ "dataset_id": dataset_id, "limit": limit.unwrap_or(50) }),
        )
        .await
        .map_err(|e| e.to_string())
}

#[tauri::command]
pub async fn eval_get_run(
    state: State<'_, AppState>,
    run_id: String,
) -> Result<Value, String> {
    state
        .sidecar
        .call("eval.get_run", json!({ "run_id": run_id }))
        .await
        .map_err(|e| e.to_string())
}

#[tauri::command]
pub async fn eval_delete_run(
    state: State<'_, AppState>,
    run_id: String,
) -> Result<Value, String> {
    state
        .sidecar
        .call("eval.delete_run", json!({ "run_id": run_id }))
        .await
        .map_err(|e| e.to_string())
}
