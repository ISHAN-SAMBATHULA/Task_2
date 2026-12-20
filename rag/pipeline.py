"""High-level pipelines: ingestion (load -> multi-strategy chunk -> embed -> persist) and RAG question answering."""
from __future__ import annotations

import hashlib
from contextlib import nullcontext
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterator, Optional, Sequence

from .chunking import ChunkStats, chunk_stats, compare_strategies, create_chunker
from .config import Settings
from .loaders import load_file
from .retrieval import (
    BM25Index,
    BaseRetriever,
    Hit,
    HybridRetriever,
    RetrievalComparison,
    compare_retrievers,
    create_retriever,
)
from .store import VectorStore

ProgressFn = Callable[[str, float], None]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


@dataclass
class IngestResult:
    name: str
    status: str  # "ingested" | "skipped" | "empty" | "dry_run"
    n_chunks: int = 0
    strategy: str = "semantic"
    chunks: list[str] = field(default_factory=list)


def _chunk_params_for(strategy: str, settings: Settings, overrides: dict) -> dict:
    strategy_key = strategy.strip().lower()
    if strategy_key == "fixed":
        params: dict = {"chunk_size": settings.chunk_size, "chunk_overlap": settings.chunk_overlap}
    elif strategy_key == "recursive":
        params = {"chunk_size": settings.chunk_size, "chunk_overlap": settings.chunk_overlap}
    elif strategy_key == "sentence":
        params = {
            "sentences_per_chunk": settings.sentences_per_chunk,
            "sentence_overlap": settings.sentence_overlap,
            "max_chunk_chars": settings.max_chunk_chars,
        }
    elif strategy_key == "markdown":
        params = {
            "max_chunk_chars": settings.max_chunk_chars,
            "chunk_overlap": min(settings.chunk_overlap, max(0, settings.max_chunk_chars - 1)),
            "preserve_headings": True,
        }
    elif strategy_key == "semantic":
        params = {
            "breakpoint_percentile": settings.breakpoint_percentile,
            "buffer_size": settings.buffer_size,
            "min_chunk_chars": settings.min_chunk_chars,
            "max_chunk_chars": settings.max_chunk_chars,
            "overlap_sentences": settings.overlap_sentences,
        }
    else:
        raise ValueError(f"Unknown chunking strategy '{strategy_key}'.")

    for k, v in overrides.items():
        params[k] = list(v) if isinstance(v, tuple) else v
    return params


# ============================================================================ ingestion
class IngestionPipeline:
    def __init__(self, store: Optional[VectorStore], client, settings: Settings):
        self.store, self.client, self.s = store, client, settings

    def ingest_path(
        self,
        path: str | Path,
        name: Optional[str] = None,
        force: bool = False,
        progress: Optional[ProgressFn] = None,
        *,
        strategy: Optional[str] = None,
        dry_run: bool = False,
        **chunker_overrides,
    ) -> IngestResult:
        progress = progress or (lambda stage, frac: None)
        path = Path(path)
        name = name or path.name
        active_strategy = (strategy or self.s.chunk_strategy).strip().lower()

        if not dry_run and self.store is None:
            raise ValueError("VectorStore is required when dry_run=False.")
        if (active_strategy == "semantic" or not dry_run) and self.client is None:
            raise ValueError(
                "Client is required when embedding is needed (semantic strategy or dry_run=False)."
            )

        digest = sha256_file(path)

        if not dry_run and self.store is not None:
            existing = self.store.get_document(name)
            if (
                not force
                and existing
                and existing["sha256"] == digest
                and existing.get("chunk_strategy", "semantic") == active_strategy
            ):
                return IngestResult(name, "skipped", existing["n_chunks"], strategy=active_strategy)

        embed_fn = (
            (lambda texts: self.client.embed(texts, "SEMANTIC_SIMILARITY"))
            if active_strategy == "semantic"
            else None
        )
        chunker = create_chunker(
            active_strategy,
            settings=self.s,
            embed_fn=embed_fn,
            **chunker_overrides,
        )
        params = _chunk_params_for(active_strategy, self.s, chunker_overrides)

        progress("Reading file", 0.02)
        segments = load_file(
            path,
            max_file_bytes=self.s.max_file_bytes,
            max_pdf_pages=self.s.max_pdf_pages,
        )

        pieces: list[dict] = []
        for i, seg in enumerate(segments):
            progress(
                f"{active_strategy.capitalize()} chunking ({i + 1}/{len(segments)})",
                0.05 + 0.55 * i / max(len(segments), 1),
            )
            for text in chunker.split(seg.text):
                pieces.append({"text": text, "page": seg.page})
        if not pieces:
            return IngestResult(name, "empty", 0, strategy=active_strategy)
        for i, p in enumerate(pieces):
            p["chunk_idx"] = i

        if dry_run:
            progress("Done", 1.0)
            return IngestResult(
                name,
                "dry_run",
                len(pieces),
                strategy=active_strategy,
                chunks=[p["text"] for p in pieces],
            )

        progress("Embedding chunks", 0.65)
        embeddings = self.client.embed(
            [p["text"] for p in pieces],
            "RETRIEVAL_DOCUMENT",
            progress=lambda done, total: progress("Embedding chunks", 0.65 + 0.3 * done / total),
        )

        progress("Saving to FAISS + SQLite", 0.97)
        self.store.add_document(
            name,
            digest,
            pieces,
            embeddings,
            chunk_strategy=active_strategy,
            chunk_params=params,
        )
        progress("Done", 1.0)
        return IngestResult(name, "ingested", len(pieces), strategy=active_strategy)

    def preview_path(
        self,
        path: str | Path,
        *,
        strategy: Optional[str] = None,
        **chunker_overrides,
    ) -> list[dict]:
        """Return [{'text': ..., 'page': ..., 'chunk_idx': ..., 'strategy': ...}] without embedding or storing."""
        active_strategy = (strategy or self.s.chunk_strategy).strip().lower()
        embed_fn = (
            (lambda texts: self.client.embed(texts, "SEMANTIC_SIMILARITY"))
            if (active_strategy == "semantic" and self.client is not None)
            else None
        )
        chunker = create_chunker(
            active_strategy,
            settings=self.s,
            embed_fn=embed_fn,
            **chunker_overrides,
        )
        segments = load_file(
            Path(path),
            max_file_bytes=self.s.max_file_bytes,
            max_pdf_pages=self.s.max_pdf_pages,
        )
        pieces: list[dict] = []
        for seg in segments:
            for text in chunker.split(seg.text):
                pieces.append(
                    {
                        "text": text,
                        "page": seg.page,
                        "chunk_idx": len(pieces),
                        "strategy": active_strategy,
                    }
                )
        return pieces

    def compare_path(
        self,
        path: str | Path,
        strategies: Optional[Sequence[str]] = None,
        **overrides,
    ) -> dict[str, ChunkStats]:
        """Load file segments, chunk per strategy (preserving segment boundaries), and aggregate ChunkStats without touching store."""
        embed_fn = (
            (lambda texts: self.client.embed(texts, "SEMANTIC_SIMILARITY"))
            if self.client is not None
            else None
        )
        segments = load_file(
            Path(path),
            max_file_bytes=self.s.max_file_bytes,
            max_pdf_pages=self.s.max_pdf_pages,
        )
        if not segments:
            return compare_strategies(
                "",
                strategies=strategies,
                settings=self.s,
                embed_fn=embed_fn,
                **overrides,
            )

        collected: dict[str, list[str]] = {}
        for seg in segments:
            seg_stats = compare_strategies(
                seg.text,
                strategies=strategies,
                settings=self.s,
                embed_fn=embed_fn,
                **overrides,
            )
            for strat_key, st in seg_stats.items():
                collected.setdefault(strat_key, []).extend(st.chunks)

        return {strat_key: chunk_stats(chunks, strat_key) for strat_key, chunks in collected.items()}

    def ingest_paths(
        self,
        paths: Sequence[str | Path],
        *,
        force: bool = False,
        strategy: Optional[str] = None,
        dry_run: bool = False,
        progress: Optional[Callable[[Path, str, float], None]] = None,
        **chunker_overrides,
    ) -> list[IngestResult]:
        """Ingest multiple paths, batching FAISS disk persistence once at the end."""
        ctx = self.store.batch() if (not dry_run and self.store is not None) else nullcontext()
        results: list[IngestResult] = []
        with ctx:
            for raw_path in paths:
                p = Path(raw_path)
                cb = (lambda stage, frac, cur=p: progress(cur, stage, frac)) if progress else None
                results.append(
                    self.ingest_path(
                        p,
                        force=force,
                        progress=cb,
                        strategy=strategy,
                        dry_run=dry_run,
                        **chunker_overrides,
                    )
                )
        return results


# ============================================================================ question answering
SYSTEM_PROMPT = (
    "You are a precise assistant that answers questions using ONLY the provided context excerpts.\n"
    "- Cite the excerpts you use inline like [1], [2].\n"
    "- If the context does not contain the answer, say you could not find it in the documents; do not guess.\n"
    "- Be concise and well-structured. Use Markdown where it helps."
)


class RAGPipeline:
    def __init__(
        self,
        store: VectorStore,
        client,
        settings: Settings,
        *,
        pipeline: Optional[str] = None,
    ):
        self.store, self.client, self.s = store, client, settings
        self._bm25_index = BM25Index(store)
        self._retrievers: dict[str, BaseRetriever] = {}
        self.default_pipeline = (pipeline or settings.retrieval_pipeline).strip().lower()
        self.retriever = HybridRetriever(store, client, settings, bm25_index=self._bm25_index)
        self._retrievers["hybrid"] = self.retriever

    def get_retriever(self, pipeline: Optional[str] = None, **overrides) -> BaseRetriever:
        key = (pipeline or self.default_pipeline).strip().lower()
        if not overrides and key in self._retrievers:
            return self._retrievers[key]
        inst = create_retriever(
            key,
            self.store,
            self.client,
            self.s,
            bm25_index=self._bm25_index,
            **overrides,
        )
        if not overrides:
            self._retrievers[key] = inst
        return inst

    def condense_question(self, question: str, history: list[dict]) -> str:
        """Rewrite a follow-up into a standalone question (costs one extra LLM call)."""
        if not history or self.client is None:
            return question
        convo = "\n".join(f"{m['role'].capitalize()}: {m['content'][:600]}" for m in history[-6:])
        prompt = (
            "Rewrite the follow-up question as a standalone search query using the chat history for context. "
            "Return ONLY the rewritten question.\n\n"
            f"Chat history:\n{convo}\n\nFollow-up question: {question}\n\nStandalone question:"
        )
        try:
            return self.client.generate(prompt) or question
        except Exception:
            return question

    def retrieve(self, query: str, *, pipeline: Optional[str] = None, **kwargs) -> list[Hit]:
        return self.get_retriever(pipeline).retrieve(query, **kwargs)

    def compare_retrieval(
        self,
        query: str,
        *,
        pipelines: Optional[Sequence[str]] = None,
        top_k: Optional[int] = None,
        **kwargs,
    ) -> dict[str, RetrievalComparison]:
        return compare_retrievers(
            query,
            self.store,
            self.client,
            settings=self.s,
            pipelines=pipelines,
            top_k=top_k,
            **kwargs,
        )

    @staticmethod
    def build_prompt(question: str, hits: list[Hit], history: Optional[list[dict]] = None) -> str:
        context = "\n\n".join(
            f"[{i}] Source: {h.chunk.doc_name}" + (f" (page {h.chunk.page})" if h.chunk.page else "") + f"\n{h.chunk.text}"
            for i, h in enumerate(hits, 1)
        )
        convo = ""
        if history:
            convo = "Recent conversation:\n" + "\n".join(
                f"{m['role'].capitalize()}: {m['content'][:500]}" for m in history[-4:]
            ) + "\n\n"
        return f"Context excerpts:\n{context}\n\n{convo}Question: {question}\n\nAnswer:"

    def stream_answer(self, question: str, hits: list[Hit], history: Optional[list[dict]] = None) -> Iterator[str]:
        if not hits:
            yield "I couldn't find anything relevant in the indexed documents."
            return
        yield from self.client.generate_stream(self.build_prompt(question, hits, history), system=SYSTEM_PROMPT)
