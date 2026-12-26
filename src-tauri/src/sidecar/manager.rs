//! Supervises the Python backend sidecar process and multiplexes JSON-RPC over stdio.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::Duration;

use serde::Serialize;
use serde_json::{json, Value};
use tauri::{AppHandle, Emitter, Manager};
use thiserror::Error;
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use tokio::process::{Child, ChildStdin, Command};
use tokio::sync::{oneshot, Mutex, RwLock};
use tokio::time::timeout;

use crate::ipc::protocol::{EngineEventPayload, IncomingMessage, RpcRequest, PROTOCOL_VERSION};
use crate::sidecar::job_object::JobGuard;

pub const ENGINE_EVENT_NAME: &str = "lkde://event";
const DEFAULT_RPC_TIMEOUT: Duration = Duration::from_secs(30);

#[derive(Debug, Error)]
pub enum SidecarError {
    #[error("Python engine is not running")]
    NotRunning,
    #[error("Failed to locate Python runtime or engine directory: {0}")]
    LaunchConfig(String),
    #[error("Failed to spawn Python engine: {0}")]
    Spawn(String),
    #[error("IPC I/O error: {0}")]
    Io(String),
    #[error("IPC request timed out after {0:?}")]
    Timeout(Duration),
    #[error("Engine error ({code}): {message}")]
    Rpc {
        code: i64,
        message: String,
        #[allow(dead_code)]
        data: Option<Value>,
    },
    #[error("Engine disconnected while waiting for response")]
    Disconnected,
}

#[derive(Debug, Clone, Serialize)]
pub struct HostEngineStatus {
    pub state: String,
    pub pid: Option<u32>,
    pub python_executable: Option<String>,
    pub engine_dir: Option<String>,
    pub engine_version: Option<String>,
    pub protocol_version: Option<String>,
    pub last_error: Option<String>,
}

impl Default for HostEngineStatus {
    fn default() -> Self {
        Self {
            state: "stopped".into(),
            pid: None,
            python_executable: None,
            engine_dir: None,
            engine_version: None,
            protocol_version: None,
            last_error: None,
        }
    }
}

type PendingMap = HashMap<u64, oneshot::Sender<Result<Value, SidecarError>>>;

struct ActiveProcess {
    child: Child,
    stdin: Arc<Mutex<ChildStdin>>,
    _job: Option<JobGuard>,
}

pub struct SidecarManager {
    active: Mutex<Option<ActiveProcess>>,
    pending: Arc<Mutex<PendingMap>>,
    next_id: AtomicU64,
    status: Arc<RwLock<HostEngineStatus>>,
}

impl SidecarManager {
    pub fn new() -> Self {
        Self {
            active: Mutex::new(None),
            pending: Arc::new(Mutex::new(HashMap::new())),
            next_id: AtomicU64::new(1),
            status: Arc::new(RwLock::new(HostEngineStatus::default())),
        }
    }

    pub async fn status(&self) -> HostEngineStatus {
        self.status.read().await.clone()
    }

    pub async fn start(&self, app: &AppHandle) -> Result<Value, SidecarError> {
        self.stop_internal(false).await;

        let engine_dir = locate_engine_dir(app)?;
        let (python_exe, base_args) = locate_python_executable(&engine_dir)?;

        {
            let mut st = self.status.write().await;
            st.state = "starting".into();
            st.last_error = None;
            st.python_executable = Some(python_exe.clone());
            st.engine_dir = Some(engine_dir.to_string_lossy().to_string());
        }
        emit_host_status(app, "starting", "Launching local Python engine...");

        let mut cmd = Command::new(&python_exe);
        for arg in base_args {
            cmd.arg(arg);
        }
        cmd.arg("-m")
            .arg("lkde")
            .current_dir(&engine_dir)
            .env("PYTHONPATH", &engine_dir)
            .env("PYTHONUNBUFFERED", "1")
            .env("PYTHONUTF8", "1")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());

        #[cfg(windows)]
        {
            const CREATE_NO_WINDOW: u32 = 0x0800_0000;
            cmd.creation_flags(CREATE_NO_WINDOW);
        }

        let mut child = cmd.spawn().map_err(|e| {
            let msg = format!("{python_exe}: {e}");
            SidecarError::Spawn(msg)
        })?;

        let pid = child.id();
        let job = JobGuard::new_kill_on_close();
        if let (Some(j), Some(p)) = (&job, pid) {
            j.assign_pid(p);
        }

        let stdin = child
            .stdin
            .take()
            .ok_or_else(|| SidecarError::Spawn("Failed to capture child stdin".into()))?;
        let stdout = child
            .stdout
            .take()
            .ok_or_else(|| SidecarError::Spawn("Failed to capture child stdout".into()))?;
        let stderr = child
            .stderr
            .take()
            .ok_or_else(|| SidecarError::Spawn("Failed to capture child stderr".into()))?;

        let stdin = Arc::new(Mutex::new(stdin));

        // Spawn reader task for stdout (JSON-RPC responses + notifications).
        let pending_reader = Arc::clone(&self.pending);
        let status_reader = Arc::clone(&self.status);
        let app_reader = app.clone();
        tokio::spawn(async move {
            let mut lines = BufReader::new(stdout).lines();
            while let Ok(Some(line)) = lines.next_line().await {
                let trimmed = line.trim();
                if trimmed.is_empty() {
                    continue;
                }
                match serde_json::from_str::<IncomingMessage>(trimmed) {
                    Ok(msg) => {
                        if let Some(id) = msg.id {
                            let tx = pending_reader.lock().await.remove(&id);
                            if let Some(sender) = tx {
                                let res = if let Some(err) = msg.error {
                                    Err(SidecarError::Rpc {
                                        code: err.code,
                                        message: err.message,
                                        data: err.data,
                                    })
                                } else {
                                    Ok(msg.result.unwrap_or(Value::Null))
                                };
                                let _ = sender.send(res);
                            }
                        } else if let Some(method) = msg.method {
                            let payload = EngineEventPayload {
                                method,
                                params: msg.params.unwrap_or(Value::Null),
                            };
                            let _ = app_reader.emit(ENGINE_EVENT_NAME, payload);
                        }
                    }
                    Err(e) => {
                        eprintln!("[lkde-host] malformed IPC line: {e} | {trimmed}");
                    }
                }
            }

            // Fail any in-flight requests on EOF.
            let mut map = pending_reader.lock().await;
            for (_, tx) in map.drain() {
                let _ = tx.send(Err(SidecarError::Disconnected));
            }
            drop(map);

            let mut st = status_reader.write().await;
            if st.state != "stopping" && st.state != "stopped" {
                st.state = "disconnected".into();
                st.pid = None;
                let _ = app_reader.emit(
                    ENGINE_EVENT_NAME,
                    EngineEventPayload {
                        method: "system.status".into(),
                        params: json!({
                            "state": "disconnected",
                            "initialized": false,
                            "message": "Python engine stream closed unexpectedly."
                        }),
                    },
                );
            }
        });

        // Forward stderr lines to host stderr (avoid blocking child stderr pipe).
        tokio::spawn(async move {
            let mut lines = BufReader::new(stderr).lines();
            while let Ok(Some(line)) = lines.next_line().await {
                eprintln!("[lkde-engine] {line}");
            }
        });

        {
            let mut active = self.active.lock().await;
            *active = Some(ActiveProcess {
                child,
                stdin,
                _job: job,
            });
        }
        {
            let mut st = self.status.write().await;
            st.pid = pid;
        }

        // Perform protocol handshake.
        let init_result = self
            .call(
                "system.initialize",
                json!({
                    "protocol_version": PROTOCOL_VERSION,
                    "log_level": "INFO"
                }),
            )
            .await;

        match init_result {
            Ok(val) => {
                let mut st = self.status.write().await;
                st.state = "ready".into();
                st.engine_version = val
                    .get("engine_version")
                    .and_then(Value::as_str)
                    .map(String::from);
                st.protocol_version = val
                    .get("protocol_version")
                    .and_then(Value::as_str)
                    .map(String::from);
                Ok(val)
            }
            Err(err) => {
                let msg = err.to_string();
                {
                    let mut st = self.status.write().await;
                    st.state = "error".into();
                    st.last_error = Some(msg.clone());
                }
                emit_host_status(app, "error", &msg);
                self.stop_internal(false).await;
                Err(err)
            }
        }
    }

    pub async fn call(&self, method: &str, params: Value) -> Result<Value, SidecarError> {
        let stdin = {
            let active = self.active.lock().await;
            let proc = active.as_ref().ok_or(SidecarError::NotRunning)?;
            Arc::clone(&proc.stdin)
        };

        let id = self.next_id.fetch_add(1, Ordering::Relaxed);
        let req = RpcRequest::new(id, method, params);
        let line = req
            .encode_line()
            .map_err(|e| SidecarError::Io(e.to_string()))?;

        let (tx, rx) = oneshot::channel();
        self.pending.lock().await.insert(id, tx);

        {
            let mut writer = stdin.lock().await;
            if let Err(e) = writer.write_all(line.as_bytes()).await {
                self.pending.lock().await.remove(&id);
                return Err(SidecarError::Io(e.to_string()));
            }
            if let Err(e) = writer.flush().await {
                self.pending.lock().await.remove(&id);
                return Err(SidecarError::Io(e.to_string()));
            }
        }

        match timeout(DEFAULT_RPC_TIMEOUT, rx).await {
            Ok(Ok(res)) => res,
            Ok(Err(_)) => Err(SidecarError::Disconnected),
            Err(_) => {
                self.pending.lock().await.remove(&id);
                Err(SidecarError::Timeout(DEFAULT_RPC_TIMEOUT))
            }
        }
    }

    pub async fn shutdown(&self) {
        self.stop_internal(true).await;
    }

    async fn stop_internal(&self, try_graceful: bool) {
        {
            let mut st = self.status.write().await;
            st.state = "stopping".into();
        }

        if try_graceful {
            let _ = timeout(
                Duration::from_secs(3),
                self.call("system.shutdown", json!({})),
            )
            .await;
        }

        let maybe_proc = self.active.lock().await.take();
        if let Some(mut proc) = maybe_proc {
            let waited = timeout(Duration::from_secs(2), proc.child.wait()).await;
            if waited.is_err() {
                let _ = proc.child.kill().await;
                let _ = proc.child.wait().await;
            }
        }

        let mut pending = self.pending.lock().await;
        for (_, tx) in pending.drain() {
            let _ = tx.send(Err(SidecarError::Disconnected));
        }
        drop(pending);

        let mut st = self.status.write().await;
        st.state = "stopped".into();
        st.pid = None;
    }
}

fn emit_host_status(app: &AppHandle, state: &str, message: &str) {
    let _ = app.emit(
        ENGINE_EVENT_NAME,
        EngineEventPayload {
            method: "system.status".into(),
            params: json!({
                "state": state,
                "initialized": state == "ready",
                "message": message,
            }),
        },
    );
}

fn locate_engine_dir(app: &AppHandle) -> Result<PathBuf, SidecarError> {
    if let Ok(env_dir) = std::env::var("LKDE_ENGINE_DIR") {
        let candidate = PathBuf::from(env_dir);
        if candidate.join("lkde").is_dir() {
            return Ok(candidate);
        }
    }

    // Check current working directory and parent (common in `tauri dev`).
    if let Ok(cwd) = std::env::current_dir() {
        for base in [cwd.clone(), cwd.parent().map(Path::to_path_buf).unwrap_or(cwd)] {
            let candidate = base.join("engine");
            if candidate.join("lkde").is_dir() {
                return Ok(candidate);
            }
        }
    }

    // Check next to executable / bundled resources.
    if let Ok(resource_dir) = app.path().resource_dir() {
        let candidate = resource_dir.join("engine");
        if candidate.join("lkde").is_dir() {
            return Ok(candidate);
        }
    }

    Err(SidecarError::LaunchConfig(
        "Could not locate 'engine/lkde'. Set LKDE_ENGINE_DIR if running from a custom directory."
            .into(),
    ))
}

fn locate_python_executable(engine_dir: &Path) -> Result<(String, Vec<String>), SidecarError> {
    if let Ok(explicit) = std::env::var("LKDE_PYTHON") {
        if !explicit.trim().is_empty() {
            return Ok((explicit, vec![]));
        }
    }

    // Prefer managed virtual environment inside `engine/.venv`.
    let venv_candidates = [
        engine_dir.join(".venv").join("Scripts").join("python.exe"),
        engine_dir.join(".venv").join("bin").join("python"),
    ];
    for candidate in venv_candidates {
        if candidate.is_file() {
            return Ok((candidate.to_string_lossy().to_string(), vec![]));
        }
    }

    #[cfg(windows)]
    {
        return Ok(("py".into(), vec!["-3.12".into()]));
    }
    #[cfg(not(windows))]
    {
        return Ok(("python3".into(), vec![]));
    }
}
