mod commands;
mod ipc;
mod os;
mod sidecar;
mod state;

use std::sync::Arc;

use tauri::{Manager, RunEvent};

use crate::state::AppState;

#[cfg_attr(mobile, tauri::mobile_entry_point)]
pub fn run() {
    let app_state = AppState::new();
    let sidecar_for_exit = Arc::clone(&app_state.sidecar);

    let app = tauri::Builder::default()
        .plugin(tauri_plugin_dialog::init())
        .plugin(tauri_plugin_opener::init())
        .manage(app_state)
        .invoke_handler(tauri::generate_handler![
            commands::engine_get_status,
            commands::engine_ping,
            commands::engine_get_overview,
            commands::engine_get_storage_usage,
            commands::engine_get_model_status,
            commands::engine_restart,
            commands::folders_list,
            commands::folders_add,
            commands::folders_update,
            commands::folders_remove,
            commands::indexing_start,
            commands::indexing_pause,
            commands::indexing_resume,
            commands::indexing_cancel,
            commands::indexing_get_status,
            commands::indexing_list_failed,
            commands::indexing_retry_failed,
            commands::documents_list,
            commands::documents_list_activity,
            commands::documents_get_preview,
            commands::documents_reindex,
            commands::documents_reembed,
            commands::documents_unindex,
            commands::documents_reindex_excluded,
            commands::settings_list_model_presets,
            commands::settings_set_model_preset,
            commands::settings_set_model_dir,
            commands::settings_download_model,
            commands::settings_cancel_model_download,
            commands::storage_rebuild_index,
            commands::search_query,
            commands::search_get_facets,
            commands::settings_get_retrieval_config,
            commands::settings_update_retrieval_config,
            commands::os_open_document,
            commands::os_reveal_path,
            commands::watcher_get_pending_changes,
            commands::watcher_acknowledge_changes,
            commands::watcher_run_consistency_check,
            commands::storage_verify_consistency,
            commands::settings_get_reliability_config,
            commands::settings_update_reliability_config,
            commands::eval_list_datasets,
            commands::eval_create_dataset,
            commands::eval_delete_dataset,
            commands::eval_get_dataset,
            commands::eval_add_query,
            commands::eval_delete_query,
            commands::eval_download_miracl,
            commands::eval_cancel_download,
            commands::eval_import_manifest,
            commands::eval_run_comparison,
            commands::eval_list_runs,
            commands::eval_get_run,
            commands::eval_delete_run,
        ])
        .setup(|app| {
            let handle = app.handle().clone();
            let sidecar = Arc::clone(&app.state::<AppState>().sidecar);
            tauri::async_runtime::spawn(async move {
                if let Err(err) = sidecar.start(&handle).await {
                    eprintln!("[lkde-host] sidecar startup error: {err}");
                }
            });
            Ok(())
        })
        .build(tauri::generate_context!())
        .expect("error while building Tauri application");

    app.run(move |_handle, event| {
        if matches!(event, RunEvent::Exit) {
            tauri::async_runtime::block_on(sidecar_for_exit.shutdown());
        }
    });
}
