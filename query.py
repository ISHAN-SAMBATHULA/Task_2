#!/usr/bin/env python
"""CLI retrieval and question answering across all Week 2 pipelines.

Examples:
    python query.py "What is semantic chunking?"
    python query.py "FAISS index" --pipeline sparse --retrieve-only
    python query.py "RRF fusion" --pipeline mmr --lambda-mult 0.5 --top-k 5
    python query.py "query expansion" --pipeline multi_query --num-queries 4 --llm-expand
    python query.py "compare pipelines" --compare --top-k 5
"""
from __future__ import annotations

import argparse
import sys
from typing import Optional

import numpy as np

from rag.config import Settings
from rag.gemini_client import GeminiClient, create_client, redact_secrets
from rag.pipeline import RAGPipeline
from rag.retrieval import RetrievalComparison, _validate_top_k, _validate_unit, list_retrieval_pipelines
from rag.store import VectorStore


class _GenerationOnlyClient:
    """Adapter exposing generation methods when compare_retrievers pre-embeds with alpha=0.0."""

    def __init__(self, inner, embed_dim: int):
        self._inner = inner
        self._embed_dim = embed_dim

    def generate(self, prompt: str, system: Optional[str] = None, temperature: float = 0.0) -> str:
        return self._inner.generate(prompt, system=system, temperature=temperature)

    def generate_stream(self, prompt: str, system: Optional[str] = None, temperature: float = 0.2):
        return self._inner.generate_stream(prompt, system=system, temperature=temperature)

    def embed(self, texts: list[str], task_type: str = "RETRIEVAL_DOCUMENT", progress=None) -> np.ndarray:
        return np.zeros((len(texts), self._embed_dim), dtype=np.float32)


def _create_embed_client(settings: Settings):
    """Instantiate the active client, falling back to Gemini if Spark uses Gemini embeddings."""
    provider = settings.llm_provider.strip().lower()
    if provider != "gemini" and not settings.spark_api_key and settings.api_key:
        return GeminiClient(settings)
    return create_client(settings)


def _build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("question", help="User question or search query")
    ap.add_argument(
        "--pipeline",
        choices=list_retrieval_pipelines(),
        default=None,
        help="Retrieval pipeline (default: RETRIEVAL_PIPELINE from .env or 'hybrid')",
    )
    ap.add_argument("--top-k", type=int, default=None, help="Number of chunks to retrieve (default: TOP_K)")
    ap.add_argument("--alpha", type=float, default=None, help="1.0=dense only, 0.0=BM25 only")
    ap.add_argument("--fusion", choices=["rrf", "weighted"], default=None, help="Hybrid fusion method")
    ap.add_argument("--lambda-mult", type=float, default=None, help="MMR relevance/diversity tradeoff [0..1]")
    ap.add_argument("--num-queries", type=int, default=None, help="Multi-query reformulation count [1..6]")
    ap.add_argument("--llm-rerank", action="store_true", help="Enable LLM reranking stage in rerank pipeline")
    ap.add_argument("--llm-expand", action="store_true", help="Enable LLM query expansion in multi_query pipeline")
    ap.add_argument("--doc-filter", action="extend", nargs="+", default=None, help="Filter by document name(s)")
    ap.add_argument(
        "--strategy-filter", action="extend", nargs="+", default=None, help="Filter by chunking strategy name(s)"
    )
    ap.add_argument("--min-score", type=float, default=None, help="Minimum score threshold for returned chunks")
    ap.add_argument("--compare", action="store_true", help="Compare retrieval pipelines without generation")
    ap.add_argument("--retrieve-only", action="store_true", help="Skip LLM generation (saves quota)")
    return ap


def _effective_alpha(pipeline: str, args: argparse.Namespace, settings: Settings) -> float:
    if pipeline == "sparse":
        return 0.0
    if pipeline == "dense":
        return 1.0
    if args.alpha is not None:
        return args.alpha
    if pipeline == "mmr":
        return 1.0
    return settings.alpha


def _require_embedding_client(settings: Settings):
    if not settings.has_embedding_key() and settings.has_generation_key():
        raise ValueError(
            "Embedding API key is missing (set GEMINI_API_KEY or SPARK_EMBED_MODEL with SPARK_API_KEY), "
            "or use --pipeline sparse / --alpha 0.0."
        )
    return _create_embed_client(settings)


def _resolve_client_and_compare_config(
    args: argparse.Namespace,
    settings: Settings,
    active_pipeline: str,
    eff_alpha: float,
) -> tuple[object, Optional[list[str]], dict]:
    has_embed = settings.has_embedding_key()
    llm_needed_for_retrieval = args.llm_rerank or args.llm_expand

    if args.compare:
        if args.alpha is not None:
            _validate_unit(args.alpha, "alpha")
        if args.lambda_mult is not None:
            _validate_unit(args.lambda_mult, "lambda_mult")
        compare_kwargs: dict = {}
        if args.fusion is not None:
            compare_kwargs["fusion"] = args.fusion
        if args.lambda_mult is not None:
            compare_kwargs["lambda_mult"] = args.lambda_mult
        if args.num_queries is not None:
            compare_kwargs["num_queries"] = args.num_queries
        if args.llm_rerank:
            compare_kwargs["use_llm_rerank"] = True
        if args.llm_expand:
            compare_kwargs["use_llm_expansion"] = True
        if args.doc_filter:
            compare_kwargs["doc_filter"] = args.doc_filter
        if args.strategy_filter:
            compare_kwargs["strategy_filter"] = args.strategy_filter
        if args.min_score is not None:
            compare_kwargs["min_score"] = args.min_score

        if llm_needed_for_retrieval:
            gen_client = create_client(settings)
            if has_embed:
                if args.alpha is not None:
                    compare_kwargs["alpha"] = args.alpha
                compare_pipelines = [active_pipeline] if args.pipeline is not None else None
                return gen_client, compare_pipelines, compare_kwargs

            if args.alpha is not None and args.alpha > 0.0:
                raise ValueError("Using --alpha > 0.0 requires an embedding API key.")
            if args.pipeline is not None:
                if active_pipeline == "dense" or (active_pipeline in ("hybrid", "mmr") and eff_alpha > 0.0):
                    raise ValueError(
                        f"Pipeline '{active_pipeline}' requires an embedding API key (or --alpha 0.0)."
                    )
                compare_pipelines = [active_pipeline]
            else:
                compare_pipelines = ["sparse", "rerank", "multi_query"]
            compare_kwargs["alpha"] = 0.0
            return _GenerationOnlyClient(gen_client, settings.embed_dim), compare_pipelines, compare_kwargs

        if has_embed:
            if args.alpha is not None:
                compare_kwargs["alpha"] = args.alpha
            compare_pipelines = [active_pipeline] if args.pipeline is not None else None
            return _create_embed_client(settings), compare_pipelines, compare_kwargs

        if args.alpha is not None and args.alpha > 0.0:
            raise ValueError("Using --alpha > 0.0 requires an embedding API key.")
        if args.pipeline is not None:
            if active_pipeline == "dense" or (active_pipeline in ("hybrid", "mmr") and eff_alpha > 0.0):
                raise ValueError(
                    f"Pipeline '{active_pipeline}' requires an embedding API key (or --alpha 0.0)."
                )
            compare_pipelines = [active_pipeline]
        else:
            compare_pipelines = ["sparse", "rerank", "multi_query"]
        compare_kwargs["alpha"] = 0.0
        return None, compare_pipelines, compare_kwargs

    if not args.retrieve_only:
        gen_client = create_client(settings)
        needs_embed = active_pipeline == "dense" or (active_pipeline != "sparse" and eff_alpha > 0.0)
        if needs_embed and not has_embed:
            raise ValueError(
                f"Pipeline '{active_pipeline}' with alpha={eff_alpha} requires an embedding API key "
                "(set GEMINI_API_KEY / SPARK_EMBED_MODEL, or use --pipeline sparse / --alpha 0.0)."
            )
        return gen_client, None, {}

    # --retrieve-only mode
    if active_pipeline == "sparse":
        return None, None, {}
    if active_pipeline in ("hybrid", "mmr") and eff_alpha == 0.0:
        return None, None, {}
    if active_pipeline in ("rerank", "multi_query"):
        if llm_needed_for_retrieval:
            gen_client = create_client(settings)
            if not has_embed and eff_alpha > 0.0:
                raise ValueError(
                    f"Pipeline '{active_pipeline}' with --llm-rerank/--llm-expand and alpha={eff_alpha} "
                    "requires an embedding API key unless --alpha 0.0 is passed."
                )
            return gen_client, None, {}
        if eff_alpha == 0.0 or not has_embed:
            return None, None, {}
        return _create_embed_client(settings), None, {}

    return _require_embedding_client(settings), None, {}


def _build_retrieve_kwargs(
    pipeline: str,
    args: argparse.Namespace,
    settings: Settings,
    eff_top_k: int,
) -> dict:
    kwargs: dict = {
        "top_k": eff_top_k,
        "doc_filter": args.doc_filter,
        "strategy_filter": args.strategy_filter,
        "min_score": args.min_score,
    }
    if pipeline == "hybrid":
        kwargs["alpha"] = args.alpha if args.alpha is not None else settings.alpha
        kwargs["fusion"] = (args.fusion or settings.fusion).strip().lower()
    elif pipeline == "mmr":
        kwargs["lambda_mult"] = args.lambda_mult if args.lambda_mult is not None else settings.mmr_lambda
        if args.alpha is not None:
            kwargs["alpha"] = args.alpha
    elif pipeline == "rerank":
        kwargs["use_llm_rerank"] = args.llm_rerank
        if args.alpha is not None:
            kwargs["alpha"] = args.alpha
    elif pipeline == "multi_query":
        kwargs["num_queries"] = args.num_queries if args.num_queries is not None else settings.multi_query_count
        kwargs["use_llm_expansion"] = args.llm_expand
        if args.alpha is not None:
            kwargs["alpha"] = args.alpha
    return kwargs


def _print_comparison(results: dict[str, RetrievalComparison], top_k: int) -> None:
    print(f"\n=== Retrieval Comparison (top_k={top_k}) ===")
    header = f"{'Pipeline':<14} {'Hits':>4} {'Latency(ms)':>12} {'TopScore':>10} {'AvgScore':>10} {'UniqueDocs':>10}"
    print(header)
    print("-" * len(header))
    for pname, cmp in results.items():
        print(
            f"{pname:<14} {cmp.n_hits:4d} {cmp.latency_ms:12.1f} "
            f"{cmp.top_score:10.4f} {cmp.avg_score:10.4f} {cmp.unique_docs:10d}"
        )
    for pname, cmp in results.items():
        print(f"\n--- {pname} ({cmp.n_hits} hits) ---")
        if not cmp.hits:
            print("  (no hits)")
            continue
        for i, h in enumerate(cmp.hits[:3], 1):
            page = f" p.{h.chunk.page}" if h.chunk.page else ""
            rerank = f"  rerank={h.rerank_score:.4f}" if h.rerank_score is not None else ""
            print(f"  [{i}] {h.chunk.doc_name}{page}  score={h.score:.4f}{rerank}")
            print(f"      {h.chunk.text[:160].replace(chr(10), ' ')}...")


def main(argv: Optional[list[str]] = None) -> int:
    ap = _build_parser()
    args = ap.parse_args(argv)

    s: Optional[Settings] = None
    try:
        s = Settings.from_env()
        active_pipeline = (args.pipeline or s.retrieval_pipeline).strip().lower()
        eff_top_k = _validate_top_k(args.top_k if args.top_k is not None else s.top_k)
        if args.alpha is not None:
            _validate_unit(args.alpha, "alpha")
        if args.lambda_mult is not None:
            _validate_unit(args.lambda_mult, "lambda_mult")
        eff_alpha = _effective_alpha(active_pipeline, args, s)

        client, compare_pipelines, compare_kwargs = _resolve_client_and_compare_config(
            args, s, active_pipeline, eff_alpha
        )

        with VectorStore(s.index_dir, s.embed_dim) as store:
            rag = RAGPipeline(store, client, s, pipeline=active_pipeline)

            if args.compare:
                results = rag.compare_retrieval(
                    args.question,
                    pipelines=compare_pipelines,
                    top_k=eff_top_k,
                    **compare_kwargs,
                )
                _print_comparison(results, eff_top_k)
                return 0

            retrieve_kwargs = _build_retrieve_kwargs(active_pipeline, args, s, eff_top_k)
            hits = rag.retrieve(args.question, pipeline=active_pipeline, **retrieve_kwargs)

            if not args.retrieve_only:
                print("\n--- Answer ---")
                for piece in rag.stream_answer(args.question, hits):
                    print(piece, end="", flush=True)
                print()

            print("\n--- Sources ---")
            if not hits:
                print("(no matching chunks)")
            for i, h in enumerate(hits, 1):
                page = f" p.{h.chunk.page}" if h.chunk.page else ""
                rerank = f"  rerank={h.rerank_score:.4f}" if h.rerank_score is not None else ""
                print(
                    f"[{i}] {h.chunk.doc_name}{page}  [{h.pipeline}]  "
                    f"score={h.score:.4f}  dense#{h.dense_rank}  bm25#{h.bm25_rank}{rerank}"
                )
                print(f"    {h.chunk.text[:200].replace(chr(10), ' ')}...")
        return 0
    except Exception as e:
        secrets = (s.api_key, s.spark_api_key) if s is not None else ()
        print(f"Error: {redact_secrets(str(e), *secrets)}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
