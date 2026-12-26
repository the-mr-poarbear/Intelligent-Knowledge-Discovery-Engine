# Local Knowledge Discovery Engine

Local-first desktop application for indexing, searching, and discovering information across local documents without uploading files to external services.

## Current Progress: Phase 1 — Desktop Foundation

Implemented:
- **React + TypeScript + Tailwind CSS + shadcn/ui** desktop shell with 4 primary sidebar sections (`Overview` with `Evaluation` tab, `Indexing`, `Search`, `Settings`).
- **Tauri 2 (Rust)** host with stdio JSON-RPC 2.0 sidecar supervisor, Windows Job Object orphan-process guard, typed commands, and event forwarding (`lkde://event`).
- **Python backend engine (`engine/lkde`)** with OS-level stdout isolation, structured rotating JSON logging, Windows RSS memory probing, and Phase 1 RPC handlers (`system.initialize`, `system.ping`, `system.get_overview`, `system.shutdown`, `storage.get_usage`, `settings.get_model_status`).
- Unit and real-subprocess stdio integration tests.

## Quick Verification

### 1. Python Backend Tests
```powershell
cd engine
.\.venv\Scripts\python.exe -m pytest -v
```

### 2. Frontend Typecheck & Build
```powershell
npm install
npm run build
```

### 3. Desktop App (requires Rust toolchain)
```powershell
npm run tauri dev
```

If Rust (`cargo`/`rustc`) is not installed yet:
```powershell
winget install --id Rustlang.Rustup -e
```
Restart your terminal afterward and run `cargo test --manifest-path src-tauri/Cargo.toml` to verify the Rust IPC codec tests, then `npm run tauri dev`.
