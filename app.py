"""Streamlit front-end for the Multi-Strategy Gemini/Spark + FAISS hybrid RAG system.   Run:  streamlit run app.py"""
from __future__ import annotations

import json
import math
import tempfile
from dataclasses import replace
from pathlib import Path
from typing import Optional

import numpy as np
import streamlit as st

from rag.chunking import STRATEGY_DESCRIPTIONS, compare_strategies
from rag.config import Settings
from rag.gemini_client import create_client, redact_secrets
from rag.loaders import SUPPORTED_EXTENSIONS, safe_resolve_under, sanitize_filename
from rag.pipeline import IngestionPipeline, RAGPipeline
from rag.retrieval import (
    BM25Index,
    RETRIEVAL_DESCRIPTIONS,
    compare_retrievers,
    create_retriever,
    evaluate_retrieval,
    list_retrieval_pipelines,
)
from rag.store import VectorStore

st.set_page_config(page_title="Multi-Strategy RAG", page_icon="📚", layout="wide")
BASE = Settings.from_env()
SAMPLE_FILE = Path(__file__).resolve().parent / "data" / "sample" / "rag_overview.md"


# --------------------------------------------------------------------------- cached resources
@st.cache_resource(show_spinner=False)
def get_store(index_dir: str, dim: int) -> VectorStore:
    return VectorStore(Path(index_dir), dim)  # loads persisted FAISS index from disk


@st.cache_resource(show_spinner=False)
def get_client(
    llm_provider: str,
    api_key: str,
    embed_model: str,
    gen_model: str,
    dim: int,
    spark_api_key: str,
    spark_base_url: str,
    spark_model: str,
    spark_embed_model: str,
):
    cfg = replace(
        BASE,
        llm_provider=llm_provider,
        api_key=api_key,
        embed_model=embed_model,
        gen_model=gen_model,
        embed_dim=dim,
        spark_api_key=spark_api_key,
        spark_base_url=spark_base_url,
        spark_model=spark_model,
        spark_embed_model=spark_embed_model,
    )
    return create_client(cfg)


def render_sources(sources: list[dict]) -> None:
    with st.expander(f"📎 Sources ({len(sources)})"):
        for s in sources:
            page = f" · page {s['page']}" if s.get("page") else ""
            pipeline_tag = f" · `{s['pipeline']}`" if s.get("pipeline") else ""
            strategy_tag = f" · `{s['strategy']}`" if s.get("strategy") else ""
            rerank_tag = (
                f" · rerank `{s['rerank_score']}`"
                if s.get("rerank_score") is not None
                else ""
            )
            ranks = f"dense #{s.get('dense_rank') or '–'} · bm25 #{s.get('bm25_rank') or '–'}"
            st.markdown(
                f"**[{s['n']}] {s['source']}**{page}{pipeline_tag}{strategy_tag}  \n"
                f"`score {s['score']}`{rerank_tag} · {ranks}"
            )
            st.caption(s["text"][:700] + ("…" if len(s["text"]) > 700 else ""))
            st.divider()


def _is_missing_cell(val) -> bool:
    if val is None:
        return True
    if isinstance(val, float):
        return math.isnan(val)
    try:
        return bool(math.isnan(val))
    except (TypeError, ValueError):
        return False


def _coerce_csv_list(val) -> list[str]:
    if _is_missing_cell(val):
        return []
    if isinstance(val, (list, tuple)):
        return [str(x).strip() for x in val if not _is_missing_cell(x) and str(x).strip()]
    if not isinstance(val, str):
        return []
    return [tok.strip() for tok in val.split(",") if tok.strip()]


def sanitize_eval_rows(rows) -> list[dict]:
    if hasattr(rows, "to_dict"):
        records = rows.to_dict("records")
    elif isinstance(rows, list):
        records = rows
    else:
        records = list(rows or [])
    cases: list[dict] = []
    for row in records:
        if not isinstance(row, dict):
            continue
        raw_q = row.get("query")
        if _is_missing_cell(raw_q):
            continue
        q_str = str(raw_q).strip()
        if not q_str:
            continue
        cases.append(
            {
                "query": q_str,
                "expected_terms": _coerce_csv_list(row.get("expected_terms")),
                "expected_docs": _coerce_csv_list(row.get("expected_docs")),
            }
        )
    return cases


def parse_eval_json_cases(raw_json: str) -> list[dict[str, str]]:
    if len(raw_json) > 200_000:
        raise ValueError("Evaluation JSON payload exceeds 200,000 characters.")
    parsed = json.loads(raw_json)
    if not isinstance(parsed, list) or not parsed:
        raise ValueError("JSON must be a non-empty array of evaluation case objects.")
    if len(parsed) > 200:
        raise ValueError("Evaluation JSON supports at most 200 cases per batch.")
    rows: list[dict[str, str]] = []
    for idx, item in enumerate(parsed, 1):
        if not isinstance(item, dict):
            raise TypeError(f"Case #{idx} must be a JSON object.")
        q = item.get("query")
        if not isinstance(q, str) or not q.strip():
            raise ValueError(f"Case #{idx} is missing a non-empty string 'query'.")
        terms = _coerce_csv_list(item.get("expected_terms"))
        docs = _coerce_csv_list(item.get("expected_docs"))
        rows.append(
            {
                "query": q.strip(),
                "expected_terms": ", ".join(terms),
                "expected_docs": ", ".join(docs),
            }
        )
    return rows


def _default_eval_rows(indexed_docs: list[dict]) -> list[dict[str, str]]:
    doc_names = [d["name"] for d in indexed_docs]
    if "rag_overview.md" in doc_names or not doc_names:
        target_doc = "rag_overview.md" if "rag_overview.md" in doc_names else ""
        return [
            {
                "query": "What is error E-4021 and why does hybrid retrieval use BM25?",
                "expected_terms": "E-4021, BM25, Reciprocal Rank Fusion",
                "expected_docs": target_doc,
            },
            {
                "query": "How does semantic chunking decide where to start a new chunk?",
                "expected_terms": "semantic chunking, sentence, similarity",
                "expected_docs": target_doc,
            },
            {
                "query": "What FAISS index types trade accuracy for speed?",
                "expected_terms": "FAISS, IVF, HNSW",
                "expected_docs": target_doc,
            },
        ]
    first_doc = doc_names[0]
    return [
        {
            "query": f"Summarize key concepts in {first_doc}",
            "expected_terms": "",
            "expected_docs": first_doc,
        }
    ]


def build_chat_retrieve_kwargs(
    pipeline: str,
    *,
    top_k: int,
    can_embed: bool,
    alpha: Optional[float],
    fusion: Optional[str],
    lambda_mult: Optional[float],
    use_llm_rerank: bool,
    num_queries: Optional[int],
    use_llm_expansion: bool,
    doc_filter: Optional[list[str]],
    strategy_filter: Optional[list[str]],
    min_score: Optional[float],
) -> dict:
    kwargs: dict = {
        "top_k": top_k,
        "doc_filter": doc_filter,
        "strategy_filter": strategy_filter,
        "min_score": min_score,
    }
    if pipeline == "hybrid":
        kwargs["alpha"] = 0.0 if not can_embed else alpha
        kwargs["fusion"] = fusion
    elif pipeline == "mmr":
        kwargs["lambda_mult"] = lambda_mult
        kwargs["alpha"] = 0.0 if not can_embed else alpha
    elif pipeline == "rerank":
        kwargs["alpha"] = 0.0 if not can_embed else alpha
        kwargs["use_llm_rerank"] = use_llm_rerank
    elif pipeline == "multi_query":
        kwargs["num_queries"] = num_queries
        kwargs["alpha"] = 0.0 if not can_embed else alpha
        kwargs["use_llm_expansion"] = use_llm_expansion
    return kwargs


# --------------------------------------------------------------------------- state
ss = st.session_state
ss.setdefault("messages", [])
ss.setdefault("uploader_key", 0)
ss.setdefault("ingest_log", [])

try:
    store = get_store(str(BASE.index_dir), BASE.embed_dim)
except ValueError as e:  # embedding-dimension mismatch with persisted index
    st.error(str(e))
    st.stop()

# --------------------------------------------------------------------------- sidebar
with st.sidebar:
    st.title("📚 Multi-Strategy RAG")

    st.subheader("🔑 API & Model Configuration")
    providers = ["gemini", "spark", "openai_compatible"]
    default_provider_idx = providers.index(BASE.llm_provider) if BASE.llm_provider in providers else 0
    llm_provider = st.selectbox("Provider", providers, index=default_provider_idx)

    api_key = BASE.api_key
    gen_model = BASE.gen_model
    spark_api_key = BASE.spark_api_key
    spark_base_url = BASE.spark_base_url
    spark_model = BASE.spark_model
    spark_embed_model = BASE.spark_embed_model

    if llm_provider == "gemini":
        api_key = (
            st.text_input(
                "Gemini API key",
                type="password",
                placeholder="loaded from .env" if BASE.api_key else "paste key",
                help="Free key: https://aistudio.google.com/apikey",
            )
            or BASE.api_key
        )
        flash_presets = ["gemini-3.5-flash", "gemini-3.5-flash-lite", "Custom..."]
        default_preset_idx = flash_presets.index(BASE.gen_model) if BASE.gen_model in flash_presets[:2] else 2
        preset_choice = st.selectbox("Generation model", flash_presets, index=default_preset_idx)
        if preset_choice == "Custom...":
            gen_model = st.text_input("Custom Gemini model", BASE.gen_model).strip() or BASE.gen_model
        else:
            gen_model = preset_choice
    else:
        spark_api_key = (
            st.text_input(
                "Spark / OpenAI-compatible API key",
                type="password",
                placeholder="loaded from .env" if BASE.spark_api_key else "paste key",
            )
            or BASE.spark_api_key
        )
        spark_base_url = (
            st.text_input(
                "Base URL",
                BASE.spark_base_url,
                help="OpenAI-compatible endpoint base URL (e.g. https://spark-api-open.xf-yun.com/v1)",
            ).strip()
            or BASE.spark_base_url
        )
        spark_model = (
            st.text_input(
                "Generation model",
                BASE.spark_model,
                help="e.g. lite, generalv3.5, 4.0Ultra, or an OpenAI-compatible model ID",
            ).strip()
            or BASE.spark_model
        )
        spark_embed_model = st.text_input(
            "Embedding model (optional)",
            BASE.spark_embed_model,
            placeholder="leave blank to use Gemini embeddings",
            help="Optional OpenAI-compatible embedding model ID. If blank, Gemini embeddings are used.",
        ).strip()
        api_key = (
            st.text_input(
                "Fallback Gemini API key (embeddings)",
                type="password",
                placeholder="loaded from .env" if BASE.api_key else "needed if Embedding model is blank",
                help="Used for embeddings when Embedding model is empty.",
            )
            or BASE.api_key
        )

    cfg = replace(
        BASE,
        llm_provider=llm_provider,
        api_key=api_key,
        gen_model=gen_model,
        spark_api_key=spark_api_key,
        spark_base_url=spark_base_url,
        spark_model=spark_model,
        spark_embed_model=spark_embed_model,
    )

    client = None
    client_error = None
    if cfg.has_generation_key():
        try:
            client = get_client(
                cfg.llm_provider,
                cfg.api_key,
                cfg.embed_model,
                cfg.gen_model,
                cfg.embed_dim,
                cfg.spark_api_key,
                cfg.spark_base_url,
                cfg.spark_model,
                cfg.spark_embed_model,
            )
        except ValueError as e:
            client_error = redact_secrets(str(e), api_key, spark_api_key)

    embed_client = client if cfg.has_embedding_key() else None
    if embed_client is None and cfg.has_embedding_key() and cfg.api_key:
        try:
            embed_client = get_client(
                "gemini",
                cfg.api_key,
                cfg.embed_model,
                cfg.gen_model,
                cfg.embed_dim,
                "",
                cfg.spark_base_url,
                cfg.spark_model,
                "",
            )
        except ValueError as e:
            embed_client = None
            if not client_error:
                client_error = redact_secrets(str(e), api_key, spark_api_key)

    can_generate = bool(client is not None and cfg.has_generation_key())
    can_embed = bool(embed_client is not None and cfg.has_embedding_key())

    if client_error:
        st.error(client_error)
    elif not can_generate and not can_embed:
        st.warning(
            "No API keys configured. Offline Retrieval Lab (`sparse`, `rerank`, `multi_query`) "
            "and Chunking Lab work with zero keys; add a key to ingest or chat."
        )
    elif not can_generate:
        st.warning(
            f"Missing {llm_provider} generation API key for Chat. "
            "Embeddings are ready for Ingest, and Retrieval Lab / Chunking Lab work."
        )
    elif not can_embed:
        st.warning(
            "Missing embedding key: add a Gemini API key or set an Embedding model to enable Ingest "
            "and dense/hybrid embedding retrieval (`sparse` / BM25 fallback Chat still works)."
        )

    st.subheader("📥 Ingest documents")
    files = st.file_uploader(
        "PDF, DOCX, TXT, MD",
        type=[e.lstrip(".") for e in sorted(SUPPORTED_EXTENSIONS)],
        accept_multiple_files=True,
        key=f"uploader_{ss.uploader_key}",
    )

    strategy_options = ["semantic", "recursive", "markdown", "sentence", "fixed"]
    default_strat_idx = strategy_options.index(BASE.chunk_strategy) if BASE.chunk_strategy in strategy_options else 0
    strategy = st.selectbox("Chunking strategy", strategy_options, index=default_strat_idx)
    quota_note = (
        "2 embedding passes (sentence windows + final chunks)"
        if strategy == "semantic"
        else "1 embedding pass (final chunks only)"
    )
    st.caption(f"{STRATEGY_DESCRIPTIONS[strategy]} Quota: {quota_note}.")

    ingest_cfg = replace(cfg, chunk_strategy=strategy)
    ingest_overrides: dict = {}

    with st.expander(f"{strategy.capitalize()} chunking settings"):
        if strategy == "semantic":
            pct = st.slider(
                "Breakpoint percentile",
                50,
                99,
                int(BASE.breakpoint_percentile),
                help="Higher = fewer, larger chunks.",
            )
            min_c, max_c = st.slider(
                "Chunk size range (chars)",
                100,
                4000,
                (BASE.min_chunk_chars, BASE.max_chunk_chars),
                step=50,
            )
            overlap_s = st.slider("Overlap (sentences)", 0, 3, BASE.overlap_sentences)
            ingest_cfg = replace(
                ingest_cfg,
                breakpoint_percentile=float(pct),
                min_chunk_chars=min_c,
                max_chunk_chars=max_c,
                overlap_sentences=overlap_s,
            )
        elif strategy in ("fixed", "recursive"):
            c_size = st.slider("Chunk size (chars)", 100, 4000, int(BASE.chunk_size), step=50)
            max_ov = max(0, c_size - 1)
            ov_key = f"ingest_{strategy}_chunk_overlap"
            ss.setdefault(ov_key, min(int(BASE.chunk_overlap), max_ov))
            ss[ov_key] = min(int(ss[ov_key]), max_ov)
            c_overlap = st.slider(
                "Chunk overlap (chars)",
                0,
                max_ov,
                step=10,
                key=ov_key,
            )
            ingest_cfg = replace(ingest_cfg, chunk_size=c_size, chunk_overlap=c_overlap)
        elif strategy == "sentence":
            spc = st.slider("Sentences per chunk", 1, 25, int(BASE.sentences_per_chunk))
            max_so = max(0, spc - 1)
            so_key = "ingest_sentence_overlap"
            ss.setdefault(so_key, min(int(BASE.sentence_overlap), max_so))
            ss[so_key] = min(int(ss[so_key]), max_so)
            if max_so == 0:
                s_overlap = st.slider(
                    "Sentence overlap",
                    0,
                    1,
                    disabled=True,
                    key=so_key,
                )
            else:
                s_overlap = st.slider(
                    "Sentence overlap",
                    0,
                    max_so,
                    key=so_key,
                )
            max_c = st.slider("Max chunk chars", 100, 4000, int(BASE.max_chunk_chars), step=50)
            ingest_cfg = replace(
                ingest_cfg,
                sentences_per_chunk=spc,
                sentence_overlap=s_overlap,
                max_chunk_chars=max_c,
            )
        elif strategy == "markdown":
            max_c = st.slider("Max chunk chars", 100, 4000, int(BASE.max_chunk_chars), step=50)
            max_ov = max(0, max_c - 1)
            ov_key = "ingest_markdown_chunk_overlap"
            ss.setdefault(ov_key, min(int(BASE.chunk_overlap), max_ov))
            ss[ov_key] = min(int(ss[ov_key]), max_ov)
            c_overlap = st.slider(
                "Chunk overlap (chars)",
                0,
                max_ov,
                step=10,
                key=ov_key,
            )
            preserve_headings = st.checkbox("Preserve heading breadcrumbs", True)
            ingest_cfg = replace(ingest_cfg, max_chunk_chars=max_c, chunk_overlap=c_overlap)
            ingest_overrides["preserve_headings"] = preserve_headings

        force = st.checkbox("Force re-ingest unchanged files", False)

    if st.button("Ingest", type="primary", disabled=not (files and can_embed), use_container_width=True):
        ingestor = IngestionPipeline(store, embed_client, ingest_cfg)
        BASE.uploads_dir.mkdir(parents=True, exist_ok=True)
        bar = st.progress(0.0)
        log = []
        with store.batch():
            for f in files:
                try:
                    file_size = getattr(f, "size", None)
                    if file_size is not None and file_size > BASE.max_file_bytes:
                        raise ValueError(
                            f"File exceeds max_file_bytes ({BASE.max_file_bytes} bytes)."
                        )
                    safe_name = sanitize_filename(f.name)
                    dest = safe_resolve_under(BASE.uploads_dir, safe_name)
                    dest.write_bytes(f.getbuffer())
                    res = ingestor.ingest_path(
                        dest,
                        name=safe_name,
                        force=force,
                        strategy=strategy,
                        progress=lambda stage, frac, n=safe_name: bar.progress(
                            min(max(frac, 0.0), 1.0), text=f"{n}: {stage}"
                        ),
                        **ingest_overrides,
                    )
                    icon = "✅" if res.status == "ingested" else "⏭️"
                    log.append(f"{icon} {res.name}: {res.status} ({res.n_chunks} chunks, {res.strategy})")
                except Exception as e:
                    safe_err = redact_secrets(str(e), api_key, spark_api_key)
                    log.append(f"❌ {f.name}: {safe_err}")
        ss.ingest_log = log
        ss.uploader_key += 1
        st.rerun()

    for line in ss.ingest_log:
        st.caption(line)

    st.subheader("🗂️ Indexed documents")
    stats = store.stats()
    indexed_docs = store.list_documents()
    st.caption(
        f"{stats['documents']} docs · {stats['chunks']} chunks · dim {stats['dim']} · "
        f"persisted in `{BASE.index_dir.name}/`"
    )
    for d in indexed_docs:
        strat_tag = d.get("chunk_strategy", "semantic")
        c1, c2 = st.columns([5, 1])
        c1.markdown(f"**{d['name']}**  \n`{d['n_chunks']} chunks` · `{strat_tag}`")
        if c2.button("🗑", key=f"del_{d['doc_id']}", help="Delete from index"):
            store.delete_document(d["name"])
            try:
                safe_resolve_under(BASE.uploads_dir, d["name"]).unlink(missing_ok=True)
            except ValueError:
                pass
            st.rerun()
    if st.button("↻ Reload index from disk", use_container_width=True):
        store.reload()
        st.rerun()

    st.subheader("🔎 Retrieval")
    pipeline_options = list_retrieval_pipelines()
    default_pipe_idx = (
        pipeline_options.index(BASE.retrieval_pipeline)
        if BASE.retrieval_pipeline in pipeline_options
        else 0
    )
    retrieval_pipeline = st.selectbox("Retrieval pipeline", pipeline_options, index=default_pipe_idx)
    st.caption(RETRIEVAL_DESCRIPTIONS[retrieval_pipeline])
    top_k = st.slider("Top-K chunks", 1, 15, min(max(int(BASE.top_k), 1), 15))

    alpha: Optional[float] = None
    fusion: Optional[str] = None
    lambda_mult: Optional[float] = None
    use_llm_rerank = False
    num_queries: Optional[int] = None
    use_llm_expansion = False

    if retrieval_pipeline == "hybrid":
        alpha = st.slider(
            "Dense ↔ BM25 weight",
            0.0,
            1.0,
            float(BASE.alpha),
            0.05,
            help="1.0 = semantic only, 0.0 = BM25 keyword only",
        )
        fusion_options = ["rrf", "weighted"]
        default_fusion_idx = fusion_options.index(BASE.fusion) if BASE.fusion in fusion_options else 0
        fusion = st.selectbox(
            "Fusion",
            fusion_options,
            index=default_fusion_idx,
            help="RRF = Reciprocal Rank Fusion",
        )
    elif retrieval_pipeline == "dense":
        st.caption("Pure semantic vector search (requires an embedding key).")
    elif retrieval_pipeline == "sparse":
        st.caption("100% offline BM25 keyword search (works with zero API keys).")
    elif retrieval_pipeline == "mmr":
        lambda_mult = st.slider(
            "MMR lambda (relevance ↔ diversity)",
            0.0,
            1.0,
            float(BASE.mmr_lambda),
            0.05,
            help="1.0 = pure relevance, 0.0 = maximum diversity",
        )
        alpha = st.slider(
            "Dense ↔ BM25 candidate weight",
            0.0,
            1.0,
            1.0,
            0.05,
            help="1.0 = dense candidates (default), 0.0 = BM25 candidates",
        )
    elif retrieval_pipeline == "rerank":
        alpha = st.slider(
            "Stage-1 Dense ↔ BM25 weight",
            0.0,
            1.0,
            float(BASE.alpha),
            0.05,
            help="1.0 = dense only, 0.0 = BM25 only (auto-fallback when no embedding key)",
        )
        use_llm_rerank = st.checkbox(
            "LLM reranking (+1 LLM call)",
            value=False,
            disabled=not can_generate,
        )
    elif retrieval_pipeline == "multi_query":
        num_queries = st.slider(
            "Query reformulations",
            1,
            6,
            min(max(int(BASE.multi_query_count), 1), 6),
        )
        alpha = st.slider(
            "Dense ↔ BM25 weight",
            0.0,
            1.0,
            float(BASE.alpha),
            0.05,
            help="1.0 = dense only, 0.0 = BM25 only (auto-fallback when no embedding key)",
        )
        use_llm_expansion = st.checkbox(
            "LLM query expansion (+1 LLM call)",
            value=False,
            disabled=not can_generate,
        )

    with st.expander("Retrieval filters"):
        doc_options = [d["name"] for d in indexed_docs]
        strat_options = sorted(
            {d.get("chunk_strategy", "semantic") for d in indexed_docs if d.get("chunk_strategy")}
        )
        doc_filter_sel = st.multiselect("Documents", options=doc_options, default=[])
        strategy_filter_sel = st.multiselect("Chunk strategies", options=strat_options, default=[])
        min_score_val = st.slider(
            "Min score (0 = disabled)",
            0.0,
            1.0,
            0.0,
            0.01,
            help="Keep at 0.0 for RRF fusion (typical RRF scores are ~0.016).",
        )
        doc_filter = doc_filter_sel or None
        strategy_filter = strategy_filter_sel or None
        min_score = None if min_score_val == 0.0 else float(min_score_val)

    rewrite = st.checkbox("Rewrite follow-ups (+1 LLM call)", True)

    if st.button("Clear chat", use_container_width=True):
        ss.messages = []
        st.rerun()

# --------------------------------------------------------------------------- main mode switcher
mode = st.radio(
    "Mode",
    ["💬 Chat", "🔬 Retrieval Lab", "🧩 Chunking Lab (Offline Preview)"],
    horizontal=True,
    label_visibility="collapsed",
)

if mode == "💬 Chat":
    active_model_label = cfg.gen_model if cfg.llm_provider == "gemini" else f"{cfg.llm_provider}:{cfg.spark_model}"
    st.header("Chat with your documents")
    st.caption(
        f"Pipeline `{retrieval_pipeline}` · active LLM `{active_model_label}` · persistent index"
    )

    for m in ss.messages:
        with st.chat_message(m["role"]):
            st.markdown(m["content"])
            if m.get("sources"):
                render_sources(m["sources"])

    has_docs = stats["chunks"] > 0
    if not has_docs:
        st.info("No documents indexed yet. Upload files in the sidebar (try `data/sample/rag_overview.md`).")

    retrieval_needs_embed = (
        retrieval_pipeline == "dense"
        or (retrieval_pipeline in ("hybrid", "mmr") and (alpha or 0.0) > 0.0)
    )
    retrieval_usable = can_embed or not retrieval_needs_embed
    if has_docs and can_generate and not retrieval_usable:
        st.warning(
            f"Pipeline `{retrieval_pipeline}`"
            + (" (with `alpha > 0.0`)" if retrieval_pipeline in ("hybrid", "mmr") else "")
            + " requires an embedding API key. Add an embedding key, set `alpha = 0.0`, "
            "or switch to `sparse` / `rerank` / `multi_query`."
        )
    elif has_docs and not can_embed and retrieval_pipeline in ("rerank", "multi_query") and (alpha or 0.0) > 0.0:
        st.info(
            f"No embedding key configured; `{retrieval_pipeline}` will run with BM25 candidate fetch (`alpha = 0.0`)."
        )

    can_chat = bool(can_generate and has_docs and retrieval_usable)
    question = st.chat_input("Ask a question about your documents…", disabled=not can_chat)
    if question:
        history = [{"role": m["role"], "content": m["content"]} for m in ss.messages]
        ss.messages.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)

        with st.chat_message("assistant"):
            try:
                rag = RAGPipeline(store, client, cfg, pipeline=retrieval_pipeline)
                retrieve_kwargs = build_chat_retrieve_kwargs(
                    retrieval_pipeline,
                    top_k=top_k,
                    can_embed=can_embed,
                    alpha=alpha,
                    fusion=fusion,
                    lambda_mult=lambda_mult,
                    use_llm_rerank=use_llm_rerank,
                    num_queries=num_queries,
                    use_llm_expansion=use_llm_expansion,
                    doc_filter=doc_filter,
                    strategy_filter=strategy_filter,
                    min_score=min_score,
                )
                with st.spinner("Retrieving…"):
                    search_q = rag.condense_question(question, history) if rewrite else question
                    hits = rag.retrieve(search_q, pipeline=retrieval_pipeline, **retrieve_kwargs)
                if search_q != question:
                    st.caption(f"🔍 Searched for: *{search_q}*")
                answer = st.write_stream(rag.stream_answer(question, hits, history))
                sources = [h.to_dict(i) for i, h in enumerate(hits, 1)]
                if sources:
                    render_sources(sources)
                ss.messages.append({"role": "assistant", "content": answer, "sources": sources})
            except Exception as e:
                st.error(f"Request failed: {redact_secrets(str(e), api_key, spark_api_key)}")
                st.caption(
                    "On free tiers this is often a rate limit (429). Wait a minute, or try "
                    "`gemini-3.5-flash-lite` or another configured provider."
                )

elif mode == "🔬 Retrieval Lab":
    st.header("🔬 Retrieval Lab")
    st.caption(
        "Compare all 6 retrieval pipelines side by side and evaluate HitRate@K, Recall@K, MRR@K, and NDCG@K. "
        "Works offline for `sparse`, `rerank`, and `multi_query` (plus `hybrid`/`mmr` at `alpha = 0.0`)."
    )

    if stats["chunks"] == 0:
        st.info(
            "No documents indexed yet. Upload and ingest documents in the sidebar "
            "(try `data/sample/rag_overview.md`) to use Retrieval Lab."
        )
    else:
        lab_embed_client = embed_client if can_embed else None
        all_pipelines = list_retrieval_pipelines()
        tab_cmp, tab_eval = st.tabs(["⚖️ Side-by-Side Comparison", "📊 Evaluation Metrics"])

        with tab_cmp:
            st.subheader("Side-by-Side Pipeline Comparison")
            if not can_embed:
                st.caption(
                    "Running without an embedding key: `dense` is disabled and `alpha` is locked to `0.0` (BM25 mode)."
                )

            cmp_query = st.text_input(
                "Query",
                value="How does hybrid retrieval combine dense search and BM25?",
                key="lab_cmp_query",
            )
            c_left, c_right = st.columns([2, 1])
            with c_left:
                cmp_avail = all_pipelines if can_embed else [p for p in all_pipelines if p != "dense"]
                cmp_default = all_pipelines if can_embed else ["sparse", "rerank", "multi_query"]
                cmp_pipelines = st.multiselect(
                    "Pipelines to compare",
                    options=cmp_avail,
                    default=cmp_default,
                    key="lab_cmp_pipelines",
                )
            with c_right:
                cmp_top_k = st.slider("Top-K", 1, 15, top_k, key="lab_cmp_top_k")

            p_col1, p_col2, p_col3, p_col4 = st.columns(4)
            cmp_alpha = p_col1.slider(
                "Alpha",
                0.0,
                1.0,
                float(BASE.alpha) if can_embed else 0.0,
                0.05,
                disabled=not can_embed,
                key="lab_cmp_alpha",
            )
            cmp_fusion = p_col2.selectbox("Hybrid fusion", ["rrf", "weighted"], key="lab_cmp_fusion")
            cmp_lambda = p_col3.slider(
                "MMR lambda",
                0.0,
                1.0,
                float(BASE.mmr_lambda),
                0.05,
                key="lab_cmp_lambda",
            )
            cmp_num_queries = p_col4.slider(
                "Multi-query count",
                1,
                6,
                min(max(int(BASE.multi_query_count), 1), 6),
                key="lab_cmp_num_queries",
            )

            f_col1, f_col2, f_col3 = st.columns(3)
            cmp_use_filters = f_col1.checkbox("Apply sidebar filters", value=True, key="lab_cmp_filters")
            cmp_llm_rerank = f_col2.checkbox(
                "LLM rerank",
                value=False,
                disabled=not (can_generate and can_embed),
                help="Requires both generation and embedding keys for side-by-side comparison.",
                key="lab_cmp_llm_rerank",
            )
            cmp_llm_expand = f_col3.checkbox(
                "LLM query expansion",
                value=False,
                disabled=not (can_generate and can_embed),
                help="Requires both generation and embedding keys for side-by-side comparison.",
                key="lab_cmp_llm_expand",
            )

            effective_cmp_pipelines = list(cmp_pipelines)
            effective_cmp_alpha = float(cmp_alpha) if can_embed else 0.0
            if not can_embed and (cmp_llm_rerank or cmp_llm_expand):
                effective_cmp_pipelines = [
                    p for p in cmp_pipelines if p in ("sparse", "rerank", "multi_query")
                ]

            if st.button(
                "Run Comparison",
                type="primary",
                disabled=not (cmp_query.strip() and effective_cmp_pipelines),
                key="lab_run_cmp",
            ):
                try:
                    cmp_kwargs: dict = {
                        "alpha": effective_cmp_alpha,
                        "fusion": cmp_fusion,
                        "lambda_mult": float(cmp_lambda),
                        "num_queries": int(cmp_num_queries),
                        "use_llm_rerank": bool(cmp_llm_rerank and can_generate and can_embed),
                        "use_llm_expansion": bool(cmp_llm_expand and can_generate and can_embed),
                    }
                    if cmp_use_filters:
                        cmp_kwargs["doc_filter"] = doc_filter
                        cmp_kwargs["strategy_filter"] = strategy_filter
                        cmp_kwargs["min_score"] = min_score
                    ss["lab_cmp_results"] = compare_retrievers(
                        cmp_query,
                        store,
                        lab_embed_client,
                        settings=cfg,
                        pipelines=effective_cmp_pipelines,
                        top_k=int(cmp_top_k),
                        **cmp_kwargs,
                    )
                except Exception as e:
                    st.error(f"Comparison failed: {redact_secrets(str(e), api_key, spark_api_key)}")

            cmp_results = ss.get("lab_cmp_results")
            if cmp_results:
                summary_rows = [
                    {
                        "pipeline": comp.pipeline,
                        "n_hits": comp.n_hits,
                        "latency_ms": round(comp.latency_ms, 2),
                        "top_score": round(comp.top_score, 4),
                        "avg_score": round(comp.avg_score, 4),
                        "unique_docs": comp.unique_docs,
                    }
                    for comp in cmp_results.values()
                ]
                st.dataframe(summary_rows, use_container_width=True, hide_index=True)

                cols = st.columns(len(cmp_results))
                for col, (pname, comp) in zip(cols, cmp_results.items()):
                    with col:
                        st.markdown(f"**`{pname}`** · {comp.n_hits} hits · {comp.latency_ms:.1f} ms")
                        if not comp.hits:
                            st.info("No hits.")
                        for idx, h in enumerate(comp.hits, 1):
                            with st.container(border=True):
                                page_str = f" · p.{h.chunk.page}" if h.chunk.page else ""
                                rerank_str = (
                                    f" · rerank `{h.rerank_score:.4f}`"
                                    if h.rerank_score is not None
                                    else ""
                                )
                                ranks_str = f"dense #{h.dense_rank or '–'} · bm25 #{h.bm25_rank or '–'}"
                                st.markdown(
                                    f"**#{idx} {h.chunk.doc_name}**{page_str} (`{h.chunk.chunk_strategy}`)"
                                )
                                st.caption(f"score `{h.score:.4f}`{rerank_str} · {ranks_str}")
                                st.caption(h.chunk.text[:350] + ("…" if len(h.chunk.text) > 350 else ""))

        with tab_eval:
            st.subheader("Retrieval Evaluation Metrics")
            st.caption(
                "Edit benchmark queries and expected relevance labels below (comma-separated `expected_terms` "
                "and/or `expected_docs`), or paste JSON cases to evaluate HitRate@K, Recall@K, MRR@K, and NDCG@K."
            )

            ss.setdefault("eval_seed_rows", _default_eval_rows(indexed_docs))
            ss.setdefault("eval_editor_version", 0)

            with st.expander("Optional: Paste / import JSON evaluation cases"):
                json_input = st.text_area(
                    "JSON benchmark array",
                    height=130,
                    placeholder='[{"query": "error E-4021", "expected_terms": ["E-4021", "BM25"], "expected_docs": ["rag_overview.md"]}]',
                    key="lab_eval_json_input",
                )
                j_col1, j_col2 = st.columns(2)
                if j_col1.button("Load JSON into table", key="lab_eval_load_json"):
                    try:
                        ss["eval_seed_rows"] = parse_eval_json_cases(json_input)
                        ss["eval_editor_version"] += 1
                        st.rerun()
                    except (json.JSONDecodeError, ValueError, TypeError) as e:
                        st.error(
                            f"Invalid JSON evaluation cases: {redact_secrets(str(e), api_key, spark_api_key)}"
                        )
                if j_col2.button("Reset starter rows", key="lab_eval_reset_rows"):
                    ss["eval_seed_rows"] = _default_eval_rows(indexed_docs)
                    ss["eval_editor_version"] += 1
                    st.rerun()

            edited_rows = st.data_editor(
                ss["eval_seed_rows"],
                num_rows="dynamic",
                use_container_width=True,
                column_config={
                    "query": st.column_config.TextColumn("Query", width="large"),
                    "expected_terms": st.column_config.TextColumn(
                        "Expected terms (comma-separated)", width="medium"
                    ),
                    "expected_docs": st.column_config.TextColumn(
                        "Expected docs (comma-separated)", width="medium"
                    ),
                },
                key=f"lab_eval_editor_{ss['eval_editor_version']}",
            )

            e_col1, e_col2, e_col3 = st.columns([2, 1, 1])
            if can_embed:
                eval_avail = all_pipelines
                eval_default = all_pipelines
            else:
                eval_avail = ["sparse", "rerank", "multi_query", "hybrid", "mmr"]
                eval_default = ["sparse", "rerank", "multi_query"]
                st.caption(
                    "Embedding key missing: `dense` is excluded and evaluated pipelines run with `alpha = 0.0` (BM25)."
                )

            eval_pipelines = e_col1.multiselect(
                "Pipelines to evaluate",
                options=eval_avail,
                default=eval_default,
                key="lab_eval_pipelines",
            )
            eval_top_k = e_col2.slider("Eval Top-K", 1, 15, top_k, key="lab_eval_top_k")
            eval_alpha = e_col3.slider(
                "Eval Alpha",
                0.0,
                1.0,
                float(BASE.alpha) if can_embed else 0.0,
                0.05,
                disabled=not can_embed,
                key="lab_eval_alpha",
            )
            eval_use_filters = st.checkbox(
                "Apply sidebar metadata/score filters during evaluation",
                value=False,
                key="lab_eval_filters",
            )

            if st.button("Run Evaluation", type="primary", key="lab_run_eval"):
                cases = sanitize_eval_rows(edited_rows)
                if not cases:
                    st.warning("Provide at least one row with a non-empty query.")
                elif not eval_pipelines:
                    st.warning("Select at least one pipeline to evaluate.")
                else:
                    try:
                        shared_bm25 = BM25Index(store)
                        eff_eval_alpha = float(eval_alpha) if can_embed else 0.0

                        # Cache query embeddings across pipelines so each unique query is embedded once.
                        class _CachedEvalClient:
                            def __init__(self, inner):
                                self._inner = inner
                                self._cache: dict[tuple[str, str], object] = {}

                            def embed(self, texts: list[str], task_type: str = "RETRIEVAL_QUERY", progress=None):
                                if self._inner is None or not texts:
                                    return np.zeros((0, BASE.embed_dim), dtype=np.float32)
                                missing = list(dict.fromkeys(t for t in texts if (task_type, t) not in self._cache))
                                if missing:
                                    vecs = self._inner.embed(missing, task_type=task_type, progress=progress)
                                    for text_item, vec in zip(missing, vecs):
                                        self._cache[(task_type, text_item)] = vec
                                return np.vstack([self._cache[(task_type, t)] for t in texts])

                        cached_eval_client = _CachedEvalClient(lab_embed_client) if lab_embed_client is not None else None
                        eval_results: list[dict] = []
                        for pname in eval_pipelines:
                            retriever = create_retriever(
                                pname,
                                store,
                                cached_eval_client,
                                cfg,
                                bm25_index=shared_bm25,
                            )
                            r_kwargs: dict = {}
                            if eval_use_filters:
                                r_kwargs["doc_filter"] = doc_filter
                                r_kwargs["strategy_filter"] = strategy_filter
                                r_kwargs["min_score"] = min_score
                            if pname == "hybrid":
                                r_kwargs["alpha"] = eff_eval_alpha
                                r_kwargs["fusion"] = cmp_fusion
                            elif pname == "mmr":
                                r_kwargs["alpha"] = eff_eval_alpha
                                r_kwargs["lambda_mult"] = float(cmp_lambda)
                            elif pname == "rerank":
                                r_kwargs["alpha"] = eff_eval_alpha
                            elif pname == "multi_query":
                                r_kwargs["alpha"] = eff_eval_alpha
                                r_kwargs["num_queries"] = int(cmp_num_queries)

                            res = evaluate_retrieval(
                                retriever,
                                cases,
                                top_k=int(eval_top_k),
                                **r_kwargs,
                            )
                            eval_results.append(
                                {
                                    "pipeline": res.pipeline,
                                    "n_queries": res.n_queries,
                                    "hit_rate": round(res.hit_rate, 4),
                                    "mean_recall": round(res.mean_recall, 4),
                                    "mrr": round(res.mrr, 4),
                                    "ndcg": round(res.ndcg, 4),
                                    "avg_latency_ms": round(res.avg_latency_ms, 2),
                                }
                            )
                        ss["lab_eval_results"] = eval_results
                    except Exception as e:
                        st.error(f"Evaluation failed: {redact_secrets(str(e), api_key, spark_api_key)}")

            eval_out = ss.get("lab_eval_results")
            if eval_out:
                st.dataframe(eval_out, use_container_width=True, hide_index=True)

else:
    st.header("🧩 Chunking Lab (Offline Preview)")
    st.caption(
        "Compare fixed, recursive, sentence, and markdown chunking offline with zero API keys "
        "(optionally include semantic chunking when an embedding key is configured)."
    )

    source_mode = st.radio(
        "Input source",
        ["Sample file (data/sample/rag_overview.md)", "Upload file", "Paste custom text"],
        horizontal=True,
    )

    c_col1, c_col2, c_col3, c_col4 = st.columns(4)
    lab_chunk_size = c_col1.number_input("Chunk size / max chars", min_value=50, max_value=4000, value=500, step=50)
    max_lab_ov = max(0, int(lab_chunk_size) - 1)
    ss.setdefault("lab_char_overlap", min(100, max_lab_ov))
    ss["lab_char_overlap"] = min(int(ss["lab_char_overlap"]), max_lab_ov)
    lab_overlap = c_col2.number_input(
        "Char overlap",
        min_value=0,
        max_value=max_lab_ov,
        step=10,
        key="lab_char_overlap",
    )
    lab_spc = c_col3.number_input("Sentences / chunk", min_value=1, max_value=25, value=4, step=1)
    max_lab_so = max(0, int(lab_spc) - 1)
    ss.setdefault("lab_sentence_overlap", min(1, max_lab_so))
    ss["lab_sentence_overlap"] = min(int(ss["lab_sentence_overlap"]), max_lab_so)
    if max_lab_so == 0:
        lab_so = c_col4.number_input(
            "Sentence overlap",
            min_value=0,
            max_value=1,
            step=1,
            disabled=True,
            key="lab_sentence_overlap",
        )
    else:
        lab_so = c_col4.number_input(
            "Sentence overlap",
            min_value=0,
            max_value=max_lab_so,
            step=1,
            key="lab_sentence_overlap",
        )

    can_semantic = bool(can_embed)
    include_semantic = st.checkbox(
        "Include semantic strategy (requires embedding API key)",
        value=False,
        disabled=not can_semantic,
    )
    lab_strategies = ["fixed", "recursive", "sentence", "markdown"]
    if include_semantic and can_semantic:
        lab_strategies.append("semantic")

    lab_results = None
    lab_error = None
    lab_overrides = {
        "chunk_size": int(lab_chunk_size),
        "chunk_overlap": int(lab_overlap),
        "sentences_per_chunk": int(lab_spc),
        "sentence_overlap": int(lab_so),
    }

    if source_mode.startswith("Sample file"):
        if SAMPLE_FILE.exists():
            try:
                lab_pipeline = IngestionPipeline(None, embed_client if include_semantic else None, cfg)
                lab_results = lab_pipeline.compare_path(SAMPLE_FILE, strategies=lab_strategies, **lab_overrides)
            except Exception as e:
                lab_error = redact_secrets(str(e), api_key, spark_api_key)
        else:
            st.warning(f"Sample file not found at `{SAMPLE_FILE}`.")
    elif source_mode == "Upload file":
        lab_file = st.file_uploader(
            "Choose a PDF, DOCX, TXT, or MD file",
            type=[e.lstrip(".") for e in sorted(SUPPORTED_EXTENSIONS)],
            key="lab_file_uploader",
        )
        if lab_file is not None:
            try:
                file_size = getattr(lab_file, "size", None)
                if file_size is not None and file_size > BASE.max_file_bytes:
                    raise ValueError(
                        f"File exceeds max_file_bytes ({BASE.max_file_bytes} bytes)."
                    )
                with tempfile.TemporaryDirectory() as tmp_dir:
                    tmp_path = safe_resolve_under(Path(tmp_dir), lab_file.name)
                    tmp_path.write_bytes(lab_file.getbuffer())
                    lab_pipeline = IngestionPipeline(None, embed_client if include_semantic else None, cfg)
                    lab_results = lab_pipeline.compare_path(tmp_path, strategies=lab_strategies, **lab_overrides)
            except Exception as e:
                lab_error = redact_secrets(str(e), api_key, spark_api_key)
        else:
            st.info("Upload a file above to preview and compare chunking strategies.")
    else:
        default_text = SAMPLE_FILE.read_text(encoding="utf-8") if SAMPLE_FILE.exists() else ""
        pasted_text = st.text_area("Paste text or Markdown", value=default_text, height=220)
        if pasted_text.strip():
            try:
                embed_fn = (
                    (lambda texts: embed_client.embed(texts, "SEMANTIC_SIMILARITY"))
                    if (include_semantic and embed_client is not None)
                    else None
                )
                lab_results = compare_strategies(
                    pasted_text,
                    strategies=lab_strategies,
                    settings=cfg,
                    embed_fn=embed_fn,
                    **lab_overrides,
                )
            except Exception as e:
                lab_error = redact_secrets(str(e), api_key, spark_api_key)
        else:
            st.info("Paste some text above to run the offline chunking comparison.")

    if lab_error:
        st.error(f"Chunking preview failed: {lab_error}")
    elif lab_results:
        st.subheader("Strategy Comparison")
        table_rows = [
            {
                "strategy": st_obj.strategy,
                "n_chunks": st_obj.n_chunks,
                "total_chars": st_obj.total_chars,
                "min_chars": st_obj.min_chars,
                "max_chars": st_obj.max_chars,
                "avg_chars": round(st_obj.avg_chars, 1),
                "median_chars": round(st_obj.median_chars, 1),
            }
            for st_obj in lab_results.values()
        ]
        st.dataframe(table_rows, use_container_width=True, hide_index=True)

        st.subheader("Inspect Individual Chunks")
        inspect_strategy = st.selectbox("Strategy to inspect", list(lab_results.keys()))
        inspected = lab_results[inspect_strategy]
        st.caption(
            f"`{inspected.strategy}` produced **{inspected.n_chunks}** chunks "
            f"(avg {inspected.avg_chars:.1f} chars, range {inspected.min_chars}–{inspected.max_chars})."
        )
        for idx, chunk_text in enumerate(inspected.chunks, 1):
            with st.expander(f"Chunk {idx} · {len(chunk_text)} chars", expanded=(idx <= 3)):
                st.code(chunk_text, language="markdown")
