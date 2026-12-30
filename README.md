# Local Knowledge Discovery Engine (LKDE)

**English** | [فارسی](./README.fa.md)

A **local-first desktop application** for indexing documents stored on your computer, searching through them using natural language and keywords, and evaluating retrieval quality — **without uploading files to external services**.

Built with **Tauri 2 (Rust)**, **React + TypeScript + Tailwind CSS**, and a modular **Python** backend communicating exclusively over **stdio JSON-RPC 2.0** (no permanent HTTP server).

> **Engine version:** `0.6.0` · **Status:** Phases 1–6 implemented (Phase 7 — Windows installer packaging pending)

---

## Features

### 1. Local Indexing Pipeline
- Add/remove tracked folders with configurable file-type filters, exclude globs, chunk size (`600` default), and overlap (`120` default).
- Supported formats (extensible parser registry): `.pdf` (PyMuPDF), `.docx` (`python-docx`), `.md` / `.markdown`, `.txt` / `.log` / `.csv` / `.rst` (`charset-normalizer`).
- **Content-hash change detection (SHA-256)** — avoids reprocessing unchanged files and detects new, modified, deleted, renamed (preserving `document_id`), and excluded files.
- **Pause, resume, cancel**, per-file error isolation, retry failed files, and startup crash recovery.
- **Indexed Files manager** with a 3-dot action menu (open file, reveal in Explorer, inspect chunks modal, re-index, force-embed, re-embed, unindex) and **Re-index excluded** button.
- **PDF & Persian/RTL hardening:**
  - Strips scanner watermarks (e.g., CamScanner), lone page numbers, and repeated margin headers/footers.
  - Detects and repairs visually reversed LTR-stored Persian PDFs while leaving English and numbers intact.
  - Flags PDFs with broken `ToUnicode` CMaps as `CORRUPTED_TEXT_ENCODING` (with optional force override).
  - Arabic/Persian character normalization (`ي`/`ك` → `ی`/`ک`, ZWNJ-safe).

### 2. Local Embeddings & Vector Storage
- **SQLite** (WAL mode + FTS5 BM25) is the **source of truth** for metadata, indexing state, settings, and evaluation history.
- **Qdrant (local embedded persistence)** stores derived, rebuildable dense vectors scoped per embedding profile.
- **Zero-PyTorch ONNX INT8 presets** (recommended for CPU and tight disk space):
  | Preset | Backend | Size | Dim | Languages |
  | --- | --- | --- | --- | --- |
  | `BGE-M3 (ONNX INT8)` *(default)* | `onnxruntime` | ~570 MB | 1024 | 100+ (strong Persian) |
  | `Multilingual E5-Small (ONNX INT8)` | `onnxruntime` | ~120 MB | 384 | 100+ (good Persian) |
  | `BGE-M3 (Full PyTorch)` | `sentence-transformers` (`[ai]`) | ~2.2 GB | 1024 | 100+ (8192 tokens) |
  | `Multilingual E5-Small` / `MiniLM-L12` / `BGE-Small EN` | `sentence-transformers` (`[ai]`) | 130–470 MB | 384 | See Settings |
- First-use cancellable download with progress bar (or point to an existing local model folder) — strictly offline afterward.

### 3. Hybrid Search & Discovery
- **Modes:** `Hybrid (RRF)`, `Semantic (Dense)`, and `Keyword (BM25 / FTS5)`.
- **Reciprocal Rank Fusion (RRF)** with configurable `k`, dense weight, BM25 weight, and an optional second-stage **ONNX cross-encoder reranker** (`bge-reranker-v2-m3-onnx-int8` when cached).
- **Smooth short-chunk length penalty** (configurable in Settings, skipped automatically when a cross-encoder reranks) so tiny headings/fragments don't outscore richer paragraphs unless strongly relevant.
- **Matching Files strip** for OS-style filename lookup (including image-only / `empty_text` PDFs) alongside stronger BM25 filename weighting.
- **Filters & UX:** folder, file extension, modification date range, limit, latency breakdown, XSS-safe term highlighting, RTL preview (`dir="auto"`), auto-scroll to matched chunk, and exact PDF page opening (SumatraPDF / Edge fallback).

### 4. Reliability & Live Monitoring
- **Watchdog** live filesystem monitoring with debounced burst coalescing (drops ephemeral temp create+delete pairs, ignores unchanged timestamp-only touches).
- **Lightweight startup consistency check** detects offline creates, edits, renames, and deletions without reprocessing every file.
- **Pending Changes banner** (`Update index` / `Dismiss` — dismissed new files persist as `excluded` so they don't re-alert on every launch).
- **Storage consistency verification & orphan repair** for Qdrant vectors and uncommitted SQLite chunks.

### 5. Built-in Evaluation System
- Accessible via **Overview → Evaluation** (linked from Settings) **and** headlessly via `lkde-eval`.
- **On-demand MIRACL-`fa` benchmark exporter** (nothing bundled in the app):
  - Choose `25 / 50 / 100` queries and pick any output folder.
  - Streams `miracl/miracl-corpus` `.jsonl.gz` shards in memory (no archive written to disk).
  - Deterministically exports passages into **mixed real-world formats** via SHA-256 of `docid` (`40% .txt`, `20% .md`, `20% .docx`, `20% .pdf`) + `manifest.json` for reproducible runs.
- **Custom datasets:** create your own queries and label your personal indexed documents (`Exact = 2`, `Related = 1`).
- **Dual scoring modes:**
  - **Strict (QA):** only exact positives count (`1` vs `0`).
  - **Discovery (Graded):** exact = `2`, judged related = `1`, unrelated = `0` — measures topic discovery while still rewarding exact answers higher in `NDCG@K`.
- Tracks `Recall@K`, `Precision@K`, `MRR`, `NDCG@K`, `p50`/`p95` latency, average embedding time, indexing throughput, RAM (RSS MB), and SQLite/Qdrant disk usage across historical runs.

#### Sample Local CPU Benchmark (`MIRACL-fa`, 39 queries, 347 mixed-format docs, no reranker)
> `BGE-M3 (ONNX INT8)`, `chunk_size=600`, `chunk_overlap=120`, `Hybrid RRF + Short-Chunk Penalty`, `K=10`

| Scoring Mode | Recall@10 | Precision@10 | MRR | NDCG@10 | p50 / p95 Latency |
| --- | :---: | :---: | :---: | :---: | :---: |
| **Strict (QA)** | `0.9821` | `0.1692` | `0.7308` | `0.7842` | `60.5 / 69.7 ms` |
| **Discovery (Graded)** | `0.9262` | `0.6821` | `1.0000` | `0.8808` | `61.6 / 66.8 ms` |

---

## Architecture Overview

```text
React + TypeScript + Tailwind UI  (4 sidebar sections: Overview, Indexing, Search, Settings)
               │  Tauri invoke() / lkde://event
               ▼
Tauri 2 Rust Host (src-tauri/)
  • Sidecar supervisor + Windows Job Object orphan guard
  • Native file dialogs & safe OS opener (exact PDF page jump)
               │  newline-delimited JSON-RPC 2.0 over stdio pipes
               ▼
Python Engine (engine/lkde/)
  ├── domain/          errors, models, data classes
  ├── ports/           interfaces (parser, chunker, embedding, vector_store, retrieval)
  ├── application/     engine, indexing, search, change_monitor, consistency, evaluation
  └── infrastructure/  SQLite (WAL + FTS5), Qdrant local, parsers, chunker, ONNX embeddings,
                       retrieval (BM25, dense, RRF, reranker), Watchdog, evaluation exporter
```

### Runtime Data Layout (Windows)
All local state is stored under `%LOCALAPPDATA%\LocalKnowledgeDiscoveryEngine\`:
- `db\lkde.sqlite` — source of truth (documents, chunks, FTS5, jobs, settings, eval runs)
- `qdrant\` — local vector persistence (derived, rebuildable)
- `models\` — downloaded/local embedding & optional reranker models
- `logs\engine.log` — structured rotating JSON logs

---

## Project Structure

```text
.
├── src/                        # React + TypeScript + Tailwind frontend
│   ├── app/                    # Sidebar shell
│   ├── components/ui/          # Reusable UI primitives
│   ├── features/
│   │   ├── overview/           # Summary dashboard & EvaluationPanel
│   │   ├── indexing/           # Folders, jobs, failed files, Indexed Files & chunk modal
│   │   ├── search/             # Hybrid search UI, Matching Files strip, RTL preview
│   │   └── settings/           # Model presets, storage, reliability, retrieval tuning
│   ├── lib/                    # Typed Tauri IPC wrappers & utilities
│   └── types/                  # Shared TypeScript IPC types
├── src-tauri/                  # Tauri 2 Rust host, IPC codec, Job Object, OS opener
├── engine/                     # Python backend package (lkde)
│   ├── lkde/                   # domain / ports / application / infrastructure / evaluation_cli
│   ├── tests/                  # Unit & integration test suite (pytest)
│   └── pyproject.toml
├── README.md                   # English documentation (primary)
└── README.fa.md                # Persian documentation (فارسی)
```

---

## Getting Started

### Prerequisites
- **Windows 10/11** (primary target)
- **Python 3.11+** (venv at `engine\.venv`)
- **Node.js 20+** and **npm**
- **Rust toolchain** (`cargo` / `rustc`) + MSVC Build Tools for Tauri 2

### 1. Python Backend Setup & Tests
```powershell
cd engine
python -m venv .venv
.\.venv\Scripts\pip.exe install -e ".[onnx,dev]"
.\.venv\Scripts\python.exe -m pytest -v
```

### 2. Frontend Dependencies & Build
```powershell
npm install
npm run build
```

### 3. Run the Desktop App
```powershell
npm run tauri dev
```

*(Optional)* Verify Rust IPC unit tests (run when `tauri dev` is stopped so the target directory isn't locked):
```powershell
cargo test --manifest-path src-tauri\Cargo.toml
```

### 4. Headless Evaluation CLI
```powershell
engine\.venv\Scripts\python.exe -m lkde.evaluation_cli --help
```
To register the `lkde-eval` command directly in the venv:
```powershell
engine\.venv\Scripts\pip.exe install --no-deps -e engine
lkde-eval list-datasets
```

---

## Roadmap

- [x] **Phase 1** — Desktop Foundation (Tauri 2, React, Python stdio JSON-RPC IPC)
- [x] **Phase 2** — Indexing (discovery, SHA-256 hashing, SQLite, parsers, chunking)
- [x] **Phase 3** — Embeddings & Vector Storage (BGE-M3 / ONNX INT8 presets, Qdrant local)
- [x] **Phase 4** — Search (dense, BM25, hybrid RRF, optional reranker, RTL preview, PDF page jump)
- [x] **Phase 5** — Reliability (Watchdog live monitoring, startup consistency check, orphan repair)
- [x] **Phase 6** — Evaluation & Optimization (metrics, MIRACL-`fa` exporter, run history, `lkde-eval`)
- [ ] **Phase 7** — Windows Packaging (NSIS installer & managed local Python environment)

### Explicit Non-Goals (Extension Points Only)
OCR/handwriting recognition, Knowledge Graphs, GraphRAG, and LLM-based Q&A are intentionally excluded from the current scope, though the parser registry (`ParserRegistry`) and retriever registration (`SearchService.register_retriever()`) are designed to accommodate them later without refactoring.
