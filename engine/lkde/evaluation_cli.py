"""Headless CLI for LKDE retrieval evaluation (`lkde-eval`)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from lkde.application.engine import EngineService
from lkde.infrastructure.evaluation.miracl_downloader import download_and_export_miracl_fa


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="lkde-eval",
        description="Run reproducible retrieval evaluations against LKDE.",
    )
    parser.add_argument("--data-dir", default=None, help="Override LKDE data directory.")
    sub = parser.add_subparsers(dest="command", required=True)

    dl = sub.add_parser("download-miracl-fa", help="Download a small mixed-format MIRACL-fa subset.")
    dl.add_argument("folder", help="Target directory for exported files and manifest.json")
    dl.add_argument("--queries", type=int, default=50, help="Number of queries (default: 50)")

    run = sub.add_parser("run", help="Run evaluation modes against an existing dataset.")
    run.add_argument("--dataset-id", required=True, help="Dataset ID from SQLite")
    run.add_argument(
        "--modes",
        default="keyword,dense,hybrid",
        help="Comma-separated modes: keyword,dense,hybrid,hybrid_rerank",
    )
    run.add_argument("--k", type=int, default=10, help="Cutoff K (default: 10)")
    run.add_argument(
        "--relevance",
        choices=("strict", "discovery"),
        default="strict",
        help="strict (positive only) or discovery (graded 2/1/0)",
    )
    run.add_argument("--no-length-penalty", action="store_true", help="Disable short-chunk penalty.")
    run.add_argument("--json", action="store_true", help="Output JSON instead of table.")

    sub.add_parser("list-datasets", help="List saved evaluation datasets.")

    args = parser.parse_args(argv)

    if args.command == "download-miracl-fa":
        res = download_and_export_miracl_fa(
            Path(args.folder).expanduser().resolve(),
            max_queries=args.queries,
            on_progress=lambda p: print(p.get("message", ""), file=sys.stderr),
        )
        print(
            json.dumps(
                {
                    "folder_path": res.folder_path,
                    "manifest_path": res.manifest_path,
                    "query_count": res.query_count,
                    "doc_count": res.doc_count,
                    "format_counts": res.format_counts,
                    "pdf_backend": res.pdf_backend,
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        return 0

    engine = EngineService()
    try:
        engine.initialize({"data_dir": args.data_dir} if args.data_dir else {})
        if args.command == "list-datasets":
            print(json.dumps(engine.eval_list_datasets({}), ensure_ascii=False, indent=2))
            return 0
        if args.command == "run":
            modes = [m.strip() for m in args.modes.split(",") if m.strip()]
            out = engine.eval_run_comparison(
                {
                    "dataset_id": args.dataset_id,
                    "modes": modes,
                    "k": args.k,
                    "relevance_mode": args.relevance,
                    "short_chunk_penalty_enabled": not args.no_length_penalty,
                }
            )
            if args.json:
                print(json.dumps(out, ensure_ascii=False, indent=2))
            else:
                print(
                    f"{'Run':<22} {'R@K':>7} {'P@K':>7} {'MRR':>7} {'NDCG@K':>8} {'p50ms':>8} {'p95ms':>8}"
                )
                for r in out["runs"]:
                    m = r["metrics"]
                    p = r["perf"]
                    print(
                        f"{r['label']:<22} {m['recall_at_k']:>7.4f} {m['precision_at_k']:>7.4f} "
                        f"{m['mrr']:>7.4f} {m['ndcg_at_k']:>8.4f} {p['latency_p50_ms']:>8.1f} {p['latency_p95_ms']:>8.1f}"
                    )
            return 0
    finally:
        engine.shutdown({})
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
