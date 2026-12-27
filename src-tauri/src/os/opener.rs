//! Safe OS integration: open documents at a specific PDF page when possible, or reveal in Explorer.

use std::path::Path;
use std::process::Command;

use serde_json::Value;
use tauri::AppHandle;
use tauri_plugin_opener::OpenerExt;

/// Open a local file, navigating to a specific page for PDFs when a supported viewer is available.
pub fn open_document(
    app: &AppHandle,
    raw_path: &str,
    location: Option<&Value>,
) -> Result<(), String> {
    let path = Path::new(raw_path);
    if !path.is_file() {
        return Err(format!("File does not exist: {raw_path}"));
    }

    let page = location
        .and_then(|loc| loc.get("page"))
        .and_then(Value::as_u64)
        .filter(|&p| p >= 1);

    let is_pdf = path
        .extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("pdf"));

    #[cfg(windows)]
    if is_pdf {
        if let Some(page_num) = page {
            if try_open_pdf_at_page_windows(path, page_num) {
                return Ok(());
            }
        }
    }

    app.opener()
        .open_path(raw_path, None::<&str>)
        .map_err(|e| format!("Failed to open document: {e}"))
}

pub fn reveal_path(app: &AppHandle, raw_path: &str) -> Result<(), String> {
    let path = Path::new(raw_path);
    if !path.exists() {
        return Err(format!("Path does not exist: {raw_path}"));
    }
    app.opener()
        .reveal_item_in_dir(path)
        .map_err(|e| format!("Failed to reveal file: {e}"))
}

#[cfg(windows)]
fn try_open_pdf_at_page_windows(path: &Path, page: u64) -> bool {
    let path_str = path.to_string_lossy();

    // 1. Prefer SumatraPDF if installed (native -page N support, fast, clean).
    let sumatra_candidates = [
        std::env::var("LOCALAPPDATA")
            .map(|d| format!(r"{d}\SumatraPDF\SumatraPDF.exe"))
            .ok(),
        Some(r"C:\Program Files\SumatraPDF\SumatraPDF.exe".to_string()),
        Some(r"C:\Program Files (x86)\SumatraPDF\SumatraPDF.exe".to_string()),
    ];
    for candidate in sumatra_candidates.into_iter().flatten() {
        if Path::new(&candidate).is_file() {
            let status = Command::new(candidate)
                .arg("-page")
                .arg(page.to_string())
                .arg(path_str.as_ref())
                .spawn();
            if status.is_ok() {
                return true;
            }
        }
    }

    // 2. Fallback to Microsoft Edge PDF viewer using #page=N fragment (preinstalled on Windows 10/11).
    let edge_candidates = [
        r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
    ];
    if let Ok(canonical) = std::fs::canonicalize(path) {
        let mut clean = canonical.to_string_lossy().to_string();
        if let Some(stripped) = clean.strip_prefix(r"\\?\") {
            clean = stripped.to_string();
        }
        let url_path = clean.replace('\\', "/");
        let file_url = format!("file:///{url_path}#page={page}");
        for exe in edge_candidates {
            if Path::new(exe).is_file() {
                if Command::new(exe).arg(&file_url).spawn().is_ok() {
                    return true;
                }
            }
        }
    }

    false
}
