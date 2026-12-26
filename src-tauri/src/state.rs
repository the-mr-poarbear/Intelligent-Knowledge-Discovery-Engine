use std::sync::Arc;

use crate::sidecar::manager::SidecarManager;

pub struct AppState {
    pub sidecar: Arc<SidecarManager>,
}

impl AppState {
    pub fn new() -> Self {
        Self {
            sidecar: Arc::new(SidecarManager::new()),
        }
    }
}
