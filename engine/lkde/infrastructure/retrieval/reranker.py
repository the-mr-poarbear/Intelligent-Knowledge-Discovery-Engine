"""Optional second-stage cross-encoder reranker (lazy-loaded, offline)."""

from __future__ import annotations

import logging
import math
import threading
from pathlib import Path
from typing import Any

from lkde.ports.retrieval import CandidateHit

logger = logging.getLogger("lkde.reranker")


class NoOpReranker:
    """Fallback used when no local cross-encoder reranker model is cached."""

    @property
    def name(self) -> str:
        return "none"

    def is_available(self) -> bool:
        return False

    def rerank(
        self,
        query: str,
        candidates: list[tuple[CandidateHit, str]],
        *,
        limit: int,
    ) -> list[CandidateHit]:
        del query
        return [c for c, _ in candidates[: max(1, limit)]]


class OnnxCrossEncoderReranker:
    """Runs a local ONNX cross-encoder (e.g. bge-reranker-v2-m3 INT8) without PyTorch."""

    def __init__(self, model_dir: Path, *, max_length: int = 512) -> None:
        self._model_dir = model_dir
        self._max_length = max_length
        self._lock = threading.Lock()
        self._session: Any = None
        self._tokenizer: Any = None
        self._input_names: set[str] = set()

    @property
    def name(self) -> str:
        return f"onnx-reranker:{self._model_dir.name}"

    def is_available(self) -> bool:
        from lkde.infrastructure.embeddings.onnx_provider import is_valid_onnx_model_dir

        return is_valid_onnx_model_dir(self._model_dir)

    def _ensure_loaded(self) -> tuple[Any, Any, set[str]]:
        with self._lock:
            if self._session is not None and self._tokenizer is not None:
                return self._session, self._tokenizer, self._input_names
            import onnxruntime as ort
            import tokenizers as tok_mod
            from tokenizers import Tokenizer

            from lkde.infrastructure.embeddings.onnx_provider import (
                _resolve_pad_token,
                find_onnx_model_file,
            )

            onnx_file = find_onnx_model_file(self._model_dir)
            tok_file = self._model_dir / "tokenizer.json"
            if onnx_file is None or not tok_file.is_file():
                raise RuntimeError(f"Reranker model missing at {self._model_dir}")

            pad_id, pad_token = _resolve_pad_token(self._model_dir)
            raw_tok = Tokenizer.from_file(str(tok_file))
            if hasattr(raw_tok, "enable_truncation"):
                raw_tok.enable_truncation(max_length=self._max_length)
                raw_tok.enable_padding(pad_id=pad_id, pad_token=pad_token)
                tokenizer = raw_tok
            else:
                raw_tok.truncation = tok_mod.Truncation(max_length=self._max_length)
                raw_tok.padding = tok_mod.Padding(pad_id=pad_id, pad_token=pad_token)
                tokenizer = raw_tok.compile()

            session = ort.InferenceSession(str(onnx_file), providers=["CPUExecutionProvider"])
            self._session = session
            self._tokenizer = tokenizer
            self._input_names = {inp.name for inp in session.get_inputs()}
            return session, tokenizer, self._input_names

    def rerank(
        self,
        query: str,
        candidates: list[tuple[CandidateHit, str]],
        *,
        limit: int,
    ) -> list[CandidateHit]:
        if not candidates:
            return []
        import numpy as np

        session, tokenizer, input_names = self._ensure_loaded()
        pairs = [(query, text) for _, text in candidates]
        encoded = tokenizer.encode_batch(pairs)
        input_ids = np.array([e.ids for e in encoded], dtype=np.int64)
        attention_mask = np.array([e.attention_mask for e in encoded], dtype=np.int64)

        feeds: dict[str, Any] = {}
        if "input_ids" in input_names:
            feeds["input_ids"] = input_ids
        if "attention_mask" in input_names:
            feeds["attention_mask"] = attention_mask
        if "token_type_ids" in input_names:
            feeds["token_type_ids"] = np.array([e.type_ids for e in encoded], dtype=np.int64)

        logits = session.run(None, feeds)[0]
        raw_scores = logits[:, 0] if logits.ndim > 1 else logits

        scored: list[CandidateHit] = []
        for (hit, _), raw in zip(candidates, raw_scores, strict=True):
            # Sigmoid maps raw cross-encoder logit -> readable [0, 1] relevance score.
            val = float(raw)
            prob = 1.0 / (1.0 + math.exp(-max(-50.0, min(50.0, val))))
            breakdown = {**hit.breakdown, "reranker": {"score": round(prob, 5), "logit": round(val, 4)}}
            scored.append(
                CandidateHit(
                    chunk_id=hit.chunk_id,
                    document_id=hit.document_id,
                    score=prob,
                    rank=0,
                    retriever=hit.retriever,
                    breakdown=breakdown,
                )
            )
        scored.sort(key=lambda h: -h.score)
        return [
            CandidateHit(
                chunk_id=h.chunk_id,
                document_id=h.document_id,
                score=h.score,
                rank=idx,
                retriever=h.retriever,
                breakdown=h.breakdown,
            )
            for idx, h in enumerate(scored[: max(1, limit)], start=1)
        ]

    def unload(self) -> None:
        with self._lock:
            self._session = None
            self._tokenizer = None
            self._input_names = set()
