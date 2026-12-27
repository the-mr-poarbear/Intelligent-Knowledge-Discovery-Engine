"""On-demand MIRACL-fa subset downloader and deterministic mixed-format exporter.

Streams gzipped corpus shards purely in memory (zero archive bloat on disk),
exports only the passages referenced by the chosen query subset, and writes
persistent `.txt`, `.md`, `.docx`, and `.pdf` files plus `manifest.json`.
"""

from __future__ import annotations

import hashlib
import html as html_lib
import json
import logging
import shutil
import subprocess
import tempfile
import threading
import urllib.request
import zlib
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from docx import Document as DocxDocument
from docx.oxml import OxmlElement
from docx.oxml.ns import qn

logger = logging.getLogger("lkde.eval.miracl")

MIRACL_TOPICS_URL = (
    "https://huggingface.co/datasets/miracl/miracl/resolve/main/"
    "miracl-v1.0-fa/topics/topics.miracl-v1.0-fa-dev.tsv"
)
MIRACL_QRELS_URL = (
    "https://huggingface.co/datasets/miracl/miracl/resolve/main/"
    "miracl-v1.0-fa/qrels/qrels.miracl-v1.0-fa-dev.tsv"
)
MIRACL_CORPUS_SHARD_URLS = tuple(
    "https://huggingface.co/datasets/miracl/miracl-corpus/resolve/main/"
    f"miracl-corpus-v1.0-fa/docs-{i}.jsonl.gz"
    for i in range(5)
)

ProgressCallback = Callable[[dict[str, Any]], None]


@dataclass(frozen=True, slots=True)
class ExportedBenchmark:
    folder_path: str
    manifest_path: str
    query_count: int
    doc_count: int
    format_counts: dict[str, int]
    queries: list[dict[str, str]]
    qrels: list[dict[str, Any]]
    pdf_backend: str


def assign_format_for_docid(docid: str) -> str:
    """Deterministic SHA-256 format split: 40% .txt, 20% .md, 20% .docx, 20% .pdf."""
    digest = hashlib.sha256(docid.encode("utf-8")).hexdigest()
    bucket = int(digest[:8], 16) % 100
    if bucket < 40:
        return ".txt"
    if bucket < 60:
        return ".md"
    if bucket < 80:
        return ".docx"
    return ".pdf"


def docid_to_stem(docid: str) -> str:
    return docid.replace("#", "_").replace("/", "_").replace("\\", "_")


def _fetch_text(url: str, *, timeout: int = 30) -> str:
    req = urllib.request.Request(url, headers={"User-Agent": "LKDE-Eval/0.6"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read().decode("utf-8")


def _parse_topics_and_qrels(
    topics_tsv: str,
    qrels_tsv: str,
    *,
    max_queries: int,
) -> tuple[list[dict[str, str]], list[dict[str, Any]], set[str]]:
    topics: dict[str, str] = {}
    for line in topics_tsv.splitlines():
        parts = line.split("\t", 1)
        if len(parts) == 2:
            qid, text = parts[0].strip(), parts[1].strip()
            if qid and text:
                topics[qid] = text

    grouped: dict[str, list[tuple[str, int]]] = {}
    for line in qrels_tsv.splitlines():
        parts = line.split("\t")
        if len(parts) < 4:
            continue
        qid = parts[0].strip()
        docid = parts[2].strip()
        try:
            raw_rel = int(parts[3].strip())
        except ValueError:
            continue
        if qid not in topics:
            continue
        # Store 2 = exact positive answer, 1 = judged negative (related topic).
        stored_rel = 2 if raw_rel > 0 else 1
        grouped.setdefault(qid, []).append((docid, stored_rel))

    # Sort by query_id for 100% reproducible subset selection across runs/machines.
    eligible_qids = [
        qid
        for qid in sorted(grouped.keys())
        if any(rel == 2 for _, rel in grouped[qid])
    ]
    selected_qids = eligible_qids[: max(1, int(max_queries))]

    queries: list[dict[str, str]] = []
    qrels_out: list[dict[str, Any]] = []
    needed_docids: set[str] = set()
    for qid in selected_qids:
        queries.append({"query_id": qid, "query_text": topics[qid]})
        for docid, stored_rel in grouped[qid]:
            needed_docids.add(docid)
            ext = assign_format_for_docid(docid)
            filename = f"{docid_to_stem(docid)}{ext}"
            qrels_out.append({"query_id": qid, "doc_ref": filename, "relevance": stored_rel})

    return queries, qrels_out, needed_docids


def _stream_corpus_passages(
    needed_docids: set[str],
    *,
    cancel_event: threading.Event | None = None,
    on_progress: ProgressCallback | None = None,
) -> dict[str, dict[str, str]]:
    found: dict[str, dict[str, str]] = {}
    total_needed = len(needed_docids)
    total_downloaded = 0

    for shard_idx, url in enumerate(MIRACL_CORPUS_SHARD_URLS, start=1):
        if len(found) >= total_needed:
            break
        if cancel_event is not None and cancel_event.is_set():
            raise InterruptedError("Benchmark download cancelled by user.")

        if on_progress is not None:
            on_progress(
                {
                    "state": "downloading",
                    "phase": "corpus",
                    "shard": shard_idx,
                    "total_shards": len(MIRACL_CORPUS_SHARD_URLS),
                    "found_docs": len(found),
                    "total_docs": total_needed,
                    "downloaded_bytes": total_downloaded,
                    "percent": round((len(found) / max(1, total_needed)) * 85.0, 1),
                    "message": f"Streaming corpus shard {shard_idx}/{len(MIRACL_CORPUS_SHARD_URLS)} ({len(found)}/{total_needed} passages found)…",
                }
            )

        req = urllib.request.Request(url, headers={"User-Agent": "LKDE-Eval/0.6"})
        decompressor = zlib.decompressobj(16 + zlib.MAX_WBITS)
        remainder = b""
        last_report_bytes = total_downloaded

        with urllib.request.urlopen(req, timeout=60) as resp:
            while len(found) < total_needed:
                if cancel_event is not None and cancel_event.is_set():
                    raise InterruptedError("Benchmark download cancelled by user.")
                chunk = resp.read(262_144)  # 256 KB chunks
                if not chunk:
                    break
                total_downloaded += len(chunk)
                try:
                    decoded = decompressor.decompress(chunk)
                except zlib.error:
                    break
                buffer = remainder + decoded
                lines = buffer.split(b"\n")
                remainder = lines.pop()

                for raw_line in lines:
                    if not raw_line:
                        continue
                    # Fast byte pre-check before JSON parsing for speed.
                    if b'"docid"' not in raw_line:
                        continue
                    try:
                        obj = json.loads(raw_line)
                    except json.JSONDecodeError:
                        continue
                    did = str(obj.get("docid", ""))
                    if did in needed_docids and did not in found:
                        found[did] = {
                            "docid": did,
                            "title": str(obj.get("title", "")).strip(),
                            "text": str(obj.get("text", "")).strip(),
                        }
                        if len(found) >= total_needed:
                            break

                if on_progress is not None and (total_downloaded - last_report_bytes >= 2_097_152):
                    last_report_bytes = total_downloaded
                    on_progress(
                        {
                            "state": "downloading",
                            "phase": "corpus",
                            "shard": shard_idx,
                            "total_shards": len(MIRACL_CORPUS_SHARD_URLS),
                            "found_docs": len(found),
                            "total_docs": total_needed,
                            "downloaded_bytes": total_downloaded,
                            "percent": round((len(found) / max(1, total_needed)) * 85.0, 1),
                            "message": f"Streaming shard {shard_idx}/{len(MIRACL_CORPUS_SHARD_URLS)} — {len(found)}/{total_needed} passages matched…",
                        }
                    )

    return found


def _write_docx_rtl(path: Path, title: str, text: str) -> None:
    doc = DocxDocument()
    for block in (title, text):
        if not block:
            continue
        p = doc.add_paragraph()
        pPr = p._p.get_or_add_pPr()
        bidi = OxmlElement("w:bidi")
        bidi.set(qn("w:val"), "1")
        pPr.append(bidi)
        run = p.add_run(block)
        run.bold = block == title and bool(title)
    doc.save(str(path))


def _find_edge_binary() -> Path | None:
    for candidate in (
        shutil.which("msedge"),
        r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
    ):
        if candidate and Path(candidate).exists():
            return Path(candidate)
    return None


def _export_pdfs_batch(items: list[tuple[Path, str, str]]) -> str:
    """
    Export all PDF passages in one batched Edge headless render (fast + crisp RTL
    ToUnicode CMaps), splitting back into individual PDFs with PyMuPDF.
    Falls back to PyMuPDF Story if Edge is unavailable.
    """
    if not items:
        return "none"
    import pymupdf as fitz

    edge = _find_edge_binary()
    if edge is not None:
        pages_html = []
        for _, title, text in items:
            safe_title = html_lib.escape(title)
            safe_body = html_lib.escape(text).replace("\n", "<br>")
            heading = f"<h2>{safe_title}</h2>" if safe_title else ""
            pages_html.append(
                f'<section class="page">{heading}<p>{safe_body}</p></section>'
            )
        full_html = (
            '<!doctype html><html dir="rtl" lang="fa"><head><meta charset="utf-8">'
            "<style>"
            "@page { size: A4; margin: 20mm; }"
            "body { font-family: Tahoma, 'Segoe UI', Arial, sans-serif; font-size: 11.5pt; "
            "direction: rtl; text-align: right; line-height: 1.8; margin: 0; }"
            ".page { page-break-after: always; break-after: page; }"
            ".page:last-child { page-break-after: auto; break-after: auto; }"
            "h2 { font-size: 14pt; margin: 0 0 12px 0; }"
            "p { margin: 0; }"
            "</style></head><body>"
            + "".join(pages_html)
            + "</body></html>"
        )
        with tempfile.TemporaryDirectory(prefix="lkde_eval_pdf_") as tmp_dir:
            html_path = Path(tmp_dir) / "batch.html"
            combined_pdf = Path(tmp_dir) / "batch.pdf"
            html_path.write_text(full_html, encoding="utf-8")
            subprocess.run(
                [
                    str(edge),
                    "--headless",
                    "--disable-gpu",
                    "--no-pdf-header-footer",
                    f"--print-to-pdf={combined_pdf}",
                    html_path.as_uri(),
                ],
                check=True,
                timeout=120,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            src = fitz.open(str(combined_pdf))
            try:
                if len(src) == len(items):
                    for page_idx, (out_path, _, _) in enumerate(items):
                        single = fitz.open()
                        single.insert_pdf(src, from_page=page_idx, to_page=page_idx)
                        single.save(str(out_path))
                        single.close()
                    return "edge-headless"
                logger.warning(
                    "Edge batch page count mismatch (%d != %d); falling back to per-item Story.",
                    len(src),
                    len(items),
                )
            finally:
                src.close()

    # Fallback: PyMuPDF Story with Windows Fonts archive (or built-in fallback).
    fonts_dir = Path(r"C:\Windows\Fonts")
    archive = fitz.Archive(str(fonts_dir)) if fonts_dir.exists() else None
    mediabox = fitz.paper_rect("a4")
    where = mediabox + (40, 40, -40, -40)
    for out_path, title, text in items:
        safe_title = html_lib.escape(title)
        safe_body = html_lib.escape(text).replace("\n", "<br>")
        heading = f"<h2>{safe_title}</h2>" if safe_title else ""
        doc_html = (
            '<!doctype html><html dir="rtl" lang="fa"><head><meta charset="utf-8">'
            "<style>body { font-family: Tahoma, Arial, sans-serif; font-size: 12pt; "
            "direction: rtl; text-align: right; line-height: 1.7; }</style></head>"
            f"<body>{heading}<p>{safe_body}</p></body></html>"
        )
        story = fitz.Story(html=doc_html, archive=archive)
        writer = fitz.DocumentWriter(str(out_path))
        more = 1
        while more:
            dev = writer.begin_page(mediabox)
            more, _ = story.place(where)
            story.draw(dev)
            writer.end_page()
        writer.close()
    return "pymupdf-story"


def download_and_export_miracl_fa(
    target_dir: Path,
    *,
    max_queries: int = 50,
    cancel_event: threading.Event | None = None,
    on_progress: ProgressCallback | None = None,
) -> ExportedBenchmark:
    target_dir.mkdir(parents=True, exist_ok=True)

    if on_progress is not None:
        on_progress(
            {
                "state": "downloading",
                "phase": "metadata",
                "percent": 2.0,
                "message": "Downloading MIRACL-fa topics & relevance judgments…",
            }
        )

    topics_tsv = _fetch_text(MIRACL_TOPICS_URL)
    qrels_tsv = _fetch_text(MIRACL_QRELS_URL)
    queries, qrels_all, needed_docids = _parse_topics_and_qrels(
        topics_tsv, qrels_tsv, max_queries=max_queries
    )

    passages = _stream_corpus_passages(
        needed_docids, cancel_event=cancel_event, on_progress=on_progress
    )

    if on_progress is not None:
        on_progress(
            {
                "state": "downloading",
                "phase": "export",
                "percent": 88.0,
                "found_docs": len(passages),
                "total_docs": len(needed_docids),
                "message": f"Writing {len(passages)} mixed-format documents (.txt/.md/.docx/.pdf)…",
            }
        )

    format_counts: dict[str, int] = {".txt": 0, ".md": 0, ".docx": 0, ".pdf": 0}
    manifest_docs: dict[str, dict[str, Any]] = {}
    pdf_batch: list[tuple[Path, str, str]] = []
    exported_filenames: set[str] = set()

    for docid in sorted(passages.keys()):
        if cancel_event is not None and cancel_event.is_set():
            raise InterruptedError("Benchmark export cancelled by user.")
        entry = passages[docid]
        title = entry["title"]
        text = entry["text"]
        ext = assign_format_for_docid(docid)
        filename = f"{docid_to_stem(docid)}{ext}"
        out_path = target_dir / filename

        if ext == ".txt":
            body = f"{title}\n\n{text}\n" if title else f"{text}\n"
            out_path.write_text(body, encoding="utf-8")
        elif ext == ".md":
            body = f"# {title}\n\n{text}\n" if title else f"{text}\n"
            out_path.write_text(body, encoding="utf-8")
        elif ext == ".docx":
            _write_docx_rtl(out_path, title, text)
        elif ext == ".pdf":
            pdf_batch.append((out_path, title, text))

        format_counts[ext] += 1
        exported_filenames.add(filename)
        manifest_docs[docid] = {
            "filename": filename,
            "ext": ext,
            "title": title,
            "docid": docid,
        }

    pdf_backend = _export_pdfs_batch(pdf_batch)

    # Record content hashes for reproducibility verification across runs.
    for info in manifest_docs.values():
        p = target_dir / info["filename"]
        if p.exists():
            info["sha256"] = hashlib.sha256(p.read_bytes()).hexdigest()

    # Keep only qrels whose passages were actually found in the corpus.
    kept_qrels = [r for r in qrels_all if r["doc_ref"] in exported_filenames]
    qids_with_pos = {r["query_id"] for r in kept_qrels if r["relevance"] == 2}
    kept_queries = [q for q in queries if q["query_id"] in qids_with_pos]
    kept_qrels = [r for r in kept_qrels if r["query_id"] in qids_with_pos]

    manifest_path = target_dir / "manifest.json"
    manifest_payload = {
        "source": "miracl-fa",
        "split": "dev",
        "query_count": len(kept_queries),
        "doc_count": len(manifest_docs),
        "format_counts": format_counts,
        "pdf_backend": pdf_backend,
        "docs": manifest_docs,
        "queries": kept_queries,
        "qrels": kept_qrels,
    }
    manifest_path.write_text(
        json.dumps(manifest_payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    if on_progress is not None:
        on_progress(
            {
                "state": "completed",
                "phase": "done",
                "percent": 100.0,
                "found_docs": len(manifest_docs),
                "total_docs": len(needed_docids),
                "format_counts": format_counts,
                "message": f"Exported {len(manifest_docs)} docs & {len(kept_queries)} queries to {target_dir}.",
            }
        )

    return ExportedBenchmark(
        folder_path=str(target_dir),
        manifest_path=str(manifest_path),
        query_count=len(kept_queries),
        doc_count=len(manifest_docs),
        format_counts=format_counts,
        queries=kept_queries,
        qrels=kept_qrels,
        pdf_backend=pdf_backend,
    )


def load_manifest_benchmark(folder_path: Path) -> ExportedBenchmark:
    """Load an already-exported MIRACL-fa benchmark folder offline via its manifest.json."""
    manifest_path = folder_path / "manifest.json"
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    return ExportedBenchmark(
        folder_path=str(folder_path),
        manifest_path=str(manifest_path),
        query_count=len(data.get("queries", [])),
        doc_count=len(data.get("docs", {})),
        format_counts=dict(data.get("format_counts", {})),
        queries=list(data.get("queries", [])),
        qrels=list(data.get("qrels", [])),
        pdf_backend=str(data.get("pdf_backend", "unknown")),
    )
