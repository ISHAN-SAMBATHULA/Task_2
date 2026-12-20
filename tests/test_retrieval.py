"""Offline black-box unit and integration tests for Week 2 retrieval pipelines (no API key needed).

Run:  python tests/test_retrieval.py     (or: pytest tests/test_retrieval.py)
"""
from __future__ import annotations

import contextlib
import hashlib
import inspect
import io
import json
import math
import re
import sys
import tempfile
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import query as query_cli  # noqa: E402
from rag.config import Settings  # noqa: E402
from rag.pipeline import RAGPipeline  # noqa: E402
from rag.retrieval import (  # noqa: E402
    RETRIEVAL_DESCRIPTIONS,
    RETRIEVAL_PIPELINES,
    BaseRetriever,
    BM25Index,
    DenseRetriever,
    Hit,
    HybridRetriever,
    MMRRetriever,
    MultiQueryRetriever,
    RerankRetriever,
    RetrievalComparison,
    RetrievalEvalResult,
    Retriever,
    SparseBM25Retriever,
    compare_retrievers,
    create_retriever,
    evaluate_retrieval,
    list_retrieval_pipelines,
    sanitize_query,
)
from rag.store import VectorStore  # noqa: E402

DIM = 128


class FakeClient:
    """Deterministic bag-of-words embedder + configurable LLM stub (zero network/API calls)."""

    dim = DIM

    def __init__(self, generate_reply: str = "fake", generate_fn=None):
        self.generate_reply = generate_reply
        self.generate_fn = generate_fn
        self.embed_calls: list[tuple[list[str], str]] = []
        self.generate_calls: list[str] = []

    def embed(self, texts, task_type="RETRIEVAL_DOCUMENT", progress=None):
        texts_list = list(texts)
        self.embed_calls.append((texts_list, task_type))
        out = np.zeros((len(texts_list), DIM), dtype=np.float32)
        for i, t in enumerate(texts_list):
            for w in re.findall(r"\w+", t.lower()):
                out[i, int(hashlib.md5(w.encode()).hexdigest(), 16) % DIM] += 1.0
        norms = np.linalg.norm(out, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return out / norms

    def generate(self, prompt, system=None, temperature=0.0):
        self.generate_calls.append(prompt)
        if self.generate_fn is not None:
            return self.generate_fn(prompt, system=system, temperature=temperature)
        return self.generate_reply

    def generate_stream(self, prompt, system=None, temperature=0.2):
        yield "fake answer [1]"


def make_settings(tmp: Path, **overrides) -> Settings:
    params = {
        "api_key": "",
        "spark_api_key": "",
        "llm_provider": "gemini",
        "data_dir": tmp,
        "embed_dim": DIM,
        "top_k": 5,
        "alpha": 0.5,
        "fusion": "rrf",
        "mmr_lambda": 0.65,
        "multi_query_count": 3,
        "max_query_chars": 2000,
    }
    params.update(overrides)
    return replace(Settings.from_env(), **params)


def _assert_raises(exc_type: type[BaseException], fn, *args, **kwargs) -> BaseException:
    try:
        fn(*args, **kwargs)
    except exc_type as exc:
        return exc
    except Exception as other:
        raise AssertionError(f"Expected {exc_type.__name__}, got {type(other).__name__}: {other}") from other
    raise AssertionError(f"Expected {exc_type.__name__}, but no exception was raised")


def _populate_sample_store(store: VectorStore, client: FakeClient) -> None:
    """Seed a deterministic multi-document, multi-strategy VectorStore."""
    docs = [
        (
            "alpha_notes.md",
            "sha_alpha",
            "markdown",
            [
                {
                    "text": "Error code E-4021 occurs when the FAISS index checksum fails during startup.",
                    "page": 1,
                    "chunk_idx": 0,
                },
                {
                    "text": "Reciprocal Rank Fusion (RRF) merges dense vector ranks and BM25 lexical ranks.",
                    "page": 2,
                    "chunk_idx": 1,
                },
            ],
        ),
        (
            "beta_guide.txt",
            "sha_beta",
            "fixed",
            [
                {
                    "text": "Vector embeddings capture semantic similarity across paraphrases and concepts.",
                    "page": None,
                    "chunk_idx": 0,
                },
                {
                    "text": "Maximal Marginal Relevance reduces redundancy among retrieved passages.",
                    "page": None,
                    "chunk_idx": 1,
                },
            ],
        ),
        (
            "gamma_spec.md",
            "sha_gamma",
            "sentence",
            [
                {
                    "text": "BM25 scores exact term frequency and inverse document frequency offline.",
                    "page": 3,
                    "chunk_idx": 0,
                },
                {
                    "text": "Query expansion generates diverse reformulations for multi-query fusion.",
                    "page": 4,
                    "chunk_idx": 1,
                },
            ],
        ),
    ]
    for name, sha, strategy, pieces in docs:
        embs = client.embed([p["text"] for p in pieces], "RETRIEVAL_DOCUMENT")
        store.add_document(name, sha, pieces, embs, chunk_strategy=strategy, chunk_params={"test": True})


def _invoke_query_cli(
    argv: list[str],
    settings: Settings,
    *,
    client=None,
) -> tuple[int, str, str]:
    """Invoke query.main safely regardless of whether main() takes argv or reads sys.argv."""
    buf_out = io.StringIO()
    buf_err = io.StringIO()
    with contextlib.ExitStack() as stack:
        stack.enter_context(patch("query.Settings.from_env", return_value=settings))
        stack.enter_context(patch.object(sys, "argv", ["query.py", *argv]))
        if client is not None:
            if callable(client):
                stack.enter_context(patch("query.create_client", side_effect=client))
                if hasattr(query_cli, "GeminiClient"):
                    stack.enter_context(patch("query.GeminiClient", side_effect=client))
            else:
                stack.enter_context(patch("query.create_client", return_value=client))
                if hasattr(query_cli, "GeminiClient"):
                    stack.enter_context(patch("query.GeminiClient", return_value=client))
        stack.enter_context(contextlib.redirect_stdout(buf_out))
        stack.enter_context(contextlib.redirect_stderr(buf_err))
        sig = inspect.signature(query_cli.main)
        try:
            if len(sig.parameters) >= 1:
                rc = query_cli.main(argv)
            else:
                rc = query_cli.main()
        except SystemExit as exc:
            rc = int(exc.code) if isinstance(exc.code, int) else 1
    return rc, buf_out.getvalue(), buf_err.getvalue()


# ---------------------------------------------------------------------------
# 1. Registry & Factory
# ---------------------------------------------------------------------------
def test_registry_and_factory():
    expected_order = ["hybrid", "dense", "sparse", "mmr", "rerank", "multi_query"]
    names = list_retrieval_pipelines()
    assert names == expected_order
    assert list(RETRIEVAL_PIPELINES.keys()) == expected_order

    expected_classes = {
        "hybrid": HybridRetriever,
        "dense": DenseRetriever,
        "sparse": SparseBM25Retriever,
        "mmr": MMRRetriever,
        "rerank": RerankRetriever,
        "multi_query": MultiQueryRetriever,
    }
    for name in names:
        assert RETRIEVAL_PIPELINES[name] is expected_classes[name]
        assert issubclass(RETRIEVAL_PIPELINES[name], BaseRetriever)
        assert name in RETRIEVAL_DESCRIPTIONS
        assert isinstance(RETRIEVAL_DESCRIPTIONS[name], str) and RETRIEVAL_DESCRIPTIONS[name].strip()

    with tempfile.TemporaryDirectory() as d:
        s = make_settings(Path(d))
        with VectorStore(s.index_dir, DIM) as store:
            shared_bm25 = BM25Index(store)
            for name in names:
                inst = create_retriever(f"  {name.upper()} ", store, None, s, bm25_index=shared_bm25)
                assert isinstance(inst, BaseRetriever)
                assert isinstance(inst, Retriever)
                assert inst.name == name
                assert inst._bm25_index is shared_bm25

            # Valid pipeline-specific factory overrides
            mmr = create_retriever("mmr", store, None, s, lambda_mult=0.35)
            assert isinstance(mmr, MMRRetriever) and mmr.default_lambda == 0.35

            rr = create_retriever("rerank", store, None, s, use_llm_rerank=True)
            assert isinstance(rr, RerankRetriever) and rr.use_llm_rerank is True

            mq = create_retriever("multi_query", store, None, s, num_queries=4, use_llm_expansion=True)
            assert isinstance(mq, MultiQueryRetriever)
            assert mq.default_num_queries == 4 and mq.use_llm_expansion is True

            # Unknown pipeline -> ValueError
            _assert_raises(ValueError, create_retriever, "nonexistent", store, None, s)
            _assert_raises(ValueError, create_retriever, "", store, None, s)

            # Unexpected override kwargs -> TypeError
            _assert_raises(TypeError, create_retriever, "hybrid", store, None, s, lambda_mult=0.5)
            _assert_raises(TypeError, create_retriever, "dense", store, None, s, alpha=0.5)
            _assert_raises(TypeError, create_retriever, "sparse", store, None, s, fusion="rrf")
            _assert_raises(TypeError, create_retriever, "mmr", store, None, s, num_queries=3)
            _assert_raises(TypeError, create_retriever, "rerank", store, None, s, lambda_mult=0.5)
            _assert_raises(TypeError, create_retriever, "multi_query", store, None, s, use_llm_rerank=True)


# ---------------------------------------------------------------------------
# 2. All 6 Pipelines (Dense, Sparse, Hybrid, MMR, Rerank, Multi-Query)
# ---------------------------------------------------------------------------
def test_dense_and_sparse_pipelines():
    with tempfile.TemporaryDirectory() as d:
        s = make_settings(Path(d))
        client = FakeClient()
        with VectorStore(s.index_dir, DIM) as store:
            _populate_sample_store(store, client)
            client.embed_calls.clear()

            # Dense requires client when index is non-empty
            dense_no_client = DenseRetriever(store, None, s)
            _assert_raises(ValueError, dense_no_client.retrieve, "FAISS checksum")

            # Dense ordering and hit fields
            dense = DenseRetriever(store, client, s)
            d_hits = dense.retrieve("FAISS index checksum startup", top_k=3)
            assert 1 <= len(d_hits) <= 3
            assert d_hits[0].pipeline == "dense"
            assert "E-4021" in d_hits[0].chunk.text
            assert [h.dense_rank for h in d_hits] == list(range(1, len(d_hits) + 1))
            assert all(h.dense_score is not None and h.bm25_rank is None for h in d_hits)
            assert len(client.embed_calls) == 1

            # Sparse works 100% offline with client=None
            sparse = SparseBM25Retriever(store, None, s)
            s_hits = sparse.retrieve("E-4021", top_k=3)
            assert len(s_hits) == 1
            assert s_hits[0].pipeline == "sparse"
            assert "E-4021" in s_hits[0].chunk.text
            assert s_hits[0].bm25_rank == 1 and s_hits[0].bm25_score > 0
            assert s_hits[0].dense_rank is None and s_hits[0].dense_score is None


def test_hybrid_pipeline_rrf_weighted_and_offline_alpha_zero():
    with tempfile.TemporaryDirectory() as d:
        s = make_settings(Path(d))
        client = FakeClient()
        with VectorStore(s.index_dir, DIM) as store:
            _populate_sample_store(store, client)
            client.embed_calls.clear()

            # Offline hybrid with alpha=0.0 never invokes embedding client
            hybrid_offline = HybridRetriever(store, None, s)
            off_hits = hybrid_offline.retrieve("BM25 lexical ranks", top_k=3, alpha=0.0, fusion="rrf")
            assert off_hits
            assert all(h.pipeline == "hybrid" for h in off_hits)
            assert all(h.dense_rank is None and h.bm25_rank is not None for h in off_hits)

            # Online sweep across fusion modes and alpha values
            hybrid = HybridRetriever(store, client, s)
            for fusion in ("rrf", "weighted"):
                for alpha in (0.0, 0.5, 1.0):
                    hits = hybrid.retrieve("Reciprocal Rank Fusion BM25", top_k=3, alpha=alpha, fusion=fusion)
                    assert hits
                    assert all(h.pipeline == "hybrid" for h in hits)
                    if alpha == 1.0:
                        assert all(h.bm25_rank is None and h.dense_rank is not None for h in hits)
                    elif alpha == 0.0:
                        assert all(h.dense_rank is None and h.bm25_rank is not None for h in hits)
                    else:
                        assert any(h.dense_rank is not None and h.bm25_rank is not None for h in hits)


def test_mmr_diversity_and_offline_mode():
    with tempfile.TemporaryDirectory() as d:
        s = make_settings(Path(d))
        with VectorStore(s.index_dir, DIM) as store:
            # Construct controlled L2-normalized vectors:
            # 3 near-duplicates along dims (0, 1) + 1 diverse chunk along dims (0, 2)
            def unit_vec(x: float, y: float, z: float) -> np.ndarray:
                v = np.zeros(DIM, dtype=np.float32)
                v[0], v[1], v[2] = x, y, z
                return v / np.linalg.norm(v)

            pieces = [
                {"text": "Alpha duplicate chunk one about FAISS vectors.", "page": 1, "chunk_idx": 0},
                {"text": "Alpha duplicate chunk two about FAISS vectors.", "page": 2, "chunk_idx": 1},
                {"text": "Alpha duplicate chunk three about FAISS vectors.", "page": 3, "chunk_idx": 2},
                {"text": "Diverse chunk covering BM25 lexical scoring.", "page": 4, "chunk_idx": 3},
            ]
            vecs = np.vstack(
                [
                    unit_vec(0.95, 0.312, 0.0),
                    unit_vec(0.94, 0.341, 0.0),
                    unit_vec(0.93, 0.368, 0.0),
                    unit_vec(0.70, 0.0, 0.714),
                ]
            )
            store.add_document("mmr_doc.md", "sha_mmr", pieces, vecs, chunk_strategy="fixed")
            qvec = unit_vec(1.0, 0.0, 0.0)

            mmr = MMRRetriever(store, None, s)
            # lambda_mult=1.0 -> pure relevance -> picks two near-duplicates
            pure_rel = mmr.retrieve("FAISS vectors", top_k=2, lambda_mult=1.0, alpha=1.0, qvec=qvec)
            assert len(pure_rel) == 2
            assert all("duplicate" in h.chunk.text for h in pure_rel)

            # lambda_mult=0.1 -> penalizes similarity to Dup1 -> promotes Diverse chunk
            diverse = mmr.retrieve("FAISS vectors", top_k=2, lambda_mult=0.1, alpha=1.0, qvec=qvec)
            assert len(diverse) == 2
            assert diverse[0].chunk.chunk_idx == 0
            assert diverse[1].chunk.chunk_idx == 3
            assert all(h.pipeline == "mmr" for h in diverse)

            # Offline BM25-backed MMR (alpha=0.0, client=None)
            mmr_off = mmr.retrieve("BM25 lexical", top_k=2, lambda_mult=0.5, alpha=0.0)
            assert mmr_off and any("BM25" in h.chunk.text for h in mmr_off)

            # Validation errors on lambda_mult
            _assert_raises(ValueError, MMRRetriever, store, None, s, lambda_mult=-0.1)
            _assert_raises(ValueError, MMRRetriever, store, None, s, lambda_mult=1.1)
            _assert_raises(ValueError, mmr.retrieve, "FAISS", lambda_mult=-0.01, qvec=qvec)
            _assert_raises(ValueError, mmr.retrieve, "FAISS", lambda_mult=1.01, qvec=qvec)


def test_rerank_local_offline_and_llm_mock_with_fallback():
    with tempfile.TemporaryDirectory() as d:
        s = make_settings(Path(d))
        seed_client = FakeClient()
        with VectorStore(s.index_dir, DIM) as store:
            _populate_sample_store(store, seed_client)

            # Offline fallback when client=None (even though s.alpha=0.5)
            rerank_off = RerankRetriever(store, None, s)
            off_hits = rerank_off.retrieve("Reciprocal Rank Fusion", top_k=3)
            assert off_hits
            assert all(h.pipeline == "rerank" and h.rerank_score is not None for h in off_hits)
            assert all(abs(h.score - h.rerank_score) < 1e-12 for h in off_hits)
            d0 = off_hits[0].to_dict(1)
            assert d0["pipeline"] == "rerank"
            assert d0["rerank_score"] == round(off_hits[0].rerank_score, 4)

            # Mocked LLM rerank boosts a lower-ranked passage to #1
            def fake_rerank_gen(prompt, **_kwargs):
                passages = re.findall(r'<passage id="(\d+)">(.*?)</passage>', prompt, flags=re.DOTALL)
                scored = []
                for pid, body in passages:
                    score = 1.0 if "BM25 scores exact" in body else 0.0
                    scored.append({"id": int(pid), "score": score})
                return f"Here are the scores: {json.dumps(scored)}"

            llm_client = FakeClient(generate_fn=fake_rerank_gen)
            rerank_llm = RerankRetriever(store, llm_client, s, use_llm_rerank=True)
            local_order = rerank_llm.retrieve("FAISS index", top_k=3, use_llm_rerank=False)
            assert len(local_order) >= 2
            assert "BM25 scores exact" not in local_order[0].chunk.text

            llm_hits = rerank_llm.retrieve("FAISS index", top_k=3)
            assert len(llm_client.generate_calls) == 1
            assert "BM25 scores exact" in llm_hits[0].chunk.text

            # Malformed JSON & exception in LLM rerank gracefully fall back to local scores
            bad_json_client = FakeClient(generate_reply="sorry, not json at all {broken]")
            rerank_bad = RerankRetriever(store, bad_json_client, s, use_llm_rerank=True)
            bad_hits = rerank_bad.retrieve("FAISS index", top_k=3)
            assert [h.chunk.id for h in bad_hits] == [h.chunk.id for h in local_order]

            def boom_gen(*_a, **_kw):
                raise RuntimeError("transient LLM outage")

            boom_client = FakeClient(generate_fn=boom_gen)
            rerank_boom = RerankRetriever(store, boom_client, s, use_llm_rerank=True)
            boom_hits = rerank_boom.retrieve("FAISS index", top_k=3)
            assert [h.chunk.id for h in boom_hits] == [h.chunk.id for h in local_order]


def test_multi_query_batched_embed_llm_expansion_and_offline():
    with tempfile.TemporaryDirectory() as d:
        s = make_settings(Path(d), multi_query_count=3)
        seed_client = FakeClient()
        with VectorStore(s.index_dir, DIM) as store:
            _populate_sample_store(store, seed_client)

            # Local expansion + single batched embed call across all variants
            client = FakeClient()
            mq = MultiQueryRetriever(store, client, s)
            variants = mq.expand_queries("how does reciprocal rank fusion merge ranks", count=3, use_llm=False)
            assert len(variants) == 3
            assert variants[0] == "how does reciprocal rank fusion merge ranks"

            hits = mq.retrieve("how does reciprocal rank fusion merge ranks", top_k=3)
            assert hits
            assert all(h.pipeline == "multi_query" for h in hits)
            # Single batched embed call containing all 3 variants
            assert len(client.embed_calls) == 1
            assert len(client.embed_calls[0][0]) == 3

            # Offline fallback (client=None, even with default alpha=0.5)
            mq_off = MultiQueryRetriever(store, None, s)
            off_hits = mq_off.retrieve("error code E-4021", top_k=2)
            assert off_hits and "E-4021" in off_hits[0].chunk.text

            # Mocked LLM expansion
            llm_client = FakeClient(
                generate_reply='["FAISS index startup error", "E-4021 checksum failure"]'
            )
            mq_llm = MultiQueryRetriever(store, llm_client, s, num_queries=3, use_llm_expansion=True)
            llm_variants = mq_llm.expand_queries("why did startup fail", count=3, use_llm=True)
            assert llm_variants == [
                "why did startup fail",
                "FAISS index startup error",
                "E-4021 checksum failure",
            ]
            llm_hits = mq_llm.retrieve("why did startup fail", top_k=3)
            assert llm_hits and any("E-4021" in h.chunk.text for h in llm_hits)
            assert len(llm_client.embed_calls) == 1
            assert len(llm_client.embed_calls[0][0]) == 3

            # Malformed LLM JSON falls back cleanly to local expansion
            bad_mq = MultiQueryRetriever(store, FakeClient(generate_reply="not-json"), s, use_llm_expansion=True)
            bad_hits = bad_mq.retrieve("reciprocal rank fusion merge ranks", top_k=2)
            assert bad_hits

            # num_queries bounds validation
            _assert_raises(ValueError, MultiQueryRetriever, store, None, s, num_queries=0)
            _assert_raises(ValueError, MultiQueryRetriever, store, None, s, num_queries=7)
            _assert_raises(ValueError, mq.retrieve, "test", num_queries=0)
            _assert_raises(ValueError, mq.retrieve, "test", num_queries=7)


# ---------------------------------------------------------------------------
# 3. Metadata & Score Filters
# ---------------------------------------------------------------------------
def test_metadata_and_score_filters():
    with tempfile.TemporaryDirectory() as d:
        s = make_settings(Path(d))
        client = FakeClient()
        with VectorStore(s.index_dir, DIM) as store:
            _populate_sample_store(store, client)

            for pname in list_retrieval_pipelines():
                r = create_retriever(pname, store, client, s)

                # doc_filter as str
                h_doc_str = r.retrieve("FAISS BM25 embeddings fusion", top_k=10, doc_filter="alpha_notes.md")
                assert h_doc_str and all(h.chunk.doc_name == "alpha_notes.md" for h in h_doc_str), pname

                # doc_filter as sequence
                h_doc_seq = r.retrieve(
                    "FAISS BM25 embeddings fusion",
                    top_k=10,
                    doc_filter=["beta_guide.txt", "gamma_spec.md"],
                )
                assert h_doc_seq and all(
                    h.chunk.doc_name in {"beta_guide.txt", "gamma_spec.md"} for h in h_doc_seq
                ), pname

                # non-matching doc_filter -> []
                assert r.retrieve("FAISS BM25", top_k=5, doc_filter="missing.pdf") == [], pname

                # strategy_filter (case-insensitive str & sequence)
                h_strat_str = r.retrieve("FAISS BM25 embeddings", top_k=10, strategy_filter="  MARKDOWN ")
                assert h_strat_str and all(h.chunk.chunk_strategy == "markdown" for h in h_strat_str), pname

                h_strat_seq = r.retrieve("FAISS BM25 embeddings", top_k=10, strategy_filter=["Fixed", "SENTENCE"])
                assert h_strat_seq and all(h.chunk.chunk_strategy in {"fixed", "sentence"} for h in h_strat_seq), pname

                # Combined matching vs disjoint filters
                h_combo = r.retrieve(
                    "FAISS BM25",
                    top_k=10,
                    doc_filter="alpha_notes.md",
                    strategy_filter="markdown",
                )
                assert h_combo and all(
                    h.chunk.doc_name == "alpha_notes.md" and h.chunk.chunk_strategy == "markdown"
                    for h in h_combo
                ), pname

                h_disjoint = r.retrieve(
                    "FAISS BM25",
                    top_k=10,
                    doc_filter="alpha_notes.md",
                    strategy_filter="fixed",
                )
                assert h_disjoint == [], pname

                # min_score thresholding
                unfiltered = r.retrieve("FAISS index checksum", top_k=5)
                assert unfiltered
                top_val = max(h.score for h in unfiltered)
                strict = r.retrieve("FAISS index checksum", top_k=5, min_score=top_val - 1e-6)
                assert strict and all(h.score >= top_val - 1e-6 for h in strict), pname
                assert r.retrieve("FAISS index checksum", top_k=5, min_score=top_val + 10.0) == [], pname


# ---------------------------------------------------------------------------
# 4. Query & Parameter Validation
# ---------------------------------------------------------------------------
def test_query_and_parameter_validation():
    # sanitize_query
    _assert_raises(TypeError, sanitize_query, None)
    _assert_raises(TypeError, sanitize_query, 12345)
    assert sanitize_query("  hello\x00\x07\x1fworld\x7f  ") == "hello world"
    assert sanitize_query("x" * 50, max_chars=50) == "x" * 50
    _assert_raises(ValueError, sanitize_query, "x" * 51, max_chars=50)
    assert sanitize_query("x" * 3000, max_chars=0) == "x" * 3000

    with tempfile.TemporaryDirectory() as d:
        s = make_settings(Path(d), max_query_chars=100)
        client = FakeClient()
        with VectorStore(s.index_dir, DIM) as store:
            _populate_sample_store(store, client)
            client.embed_calls.clear()

            for pname in list_retrieval_pipelines():
                r = create_retriever(pname, store, client, s)
                # Blank / control-only query -> [] without embedding calls
                assert r.retrieve("   \n\t\x00 ") == [], pname
                assert len(client.embed_calls) == 0
                # Exceeds max_query_chars -> ValueError
                _assert_raises(ValueError, r.retrieve, "a" * 101)
                # top_k bounds
                _assert_raises(ValueError, r.retrieve, "valid query", top_k=-1)
                _assert_raises(ValueError, r.retrieve, "valid query", top_k=101)

            # alpha bounds across alpha-accepting pipelines
            for pname in ("hybrid", "mmr", "rerank", "multi_query"):
                r = create_retriever(pname, store, client, s)
                _assert_raises(ValueError, r.retrieve, "valid", alpha=-0.1)
                _assert_raises(ValueError, r.retrieve, "valid", alpha=1.1)

            # Unknown fusion method
            hybrid = HybridRetriever(store, client, s)
            _assert_raises(ValueError, hybrid.retrieve, "valid", fusion="unknown_fusion")


# ---------------------------------------------------------------------------
# 5. compare_retrievers() & RAGPipeline.compare_retrieval()
# ---------------------------------------------------------------------------
def test_compare_retrievers_and_rag_pipeline():
    with tempfile.TemporaryDirectory() as d:
        s = make_settings(Path(d))
        client = FakeClient()
        with VectorStore(s.index_dir, DIM) as store:
            _populate_sample_store(store, client)
            client.embed_calls.clear()

            # Default with client -> all 6 pipelines, shared single query embedding
            cmp_all = compare_retrievers("Reciprocal Rank Fusion", store, client, settings=s, top_k=3)
            assert list(cmp_all.keys()) == ["hybrid", "dense", "sparse", "mmr", "rerank", "multi_query"]
            # 1 shared embedding call for ("Reciprocal Rank Fusion",) + at most 1 batched call for multi_query extra variants
            assert len(client.embed_calls) <= 2
            assert client.embed_calls[0][0] == ["Reciprocal Rank Fusion"]
            for pname, res in cmp_all.items():
                assert isinstance(res, RetrievalComparison)
                assert res.pipeline == pname
                assert res.n_hits == len(res.hits)
                assert res.latency_ms >= 0.0
                if res.hits:
                    assert res.top_score == max(h.score for h in res.hits)
                    assert math.isclose(res.avg_score, sum(h.score for h in res.hits) / len(res.hits))
                    assert res.unique_docs == len({h.chunk.doc_name for h in res.hits})

            # Default offline (client=None) -> 3-pipeline offline subset
            cmp_off = compare_retrievers("E-4021 FAISS", store, None, settings=s, top_k=3)
            assert list(cmp_off.keys()) == ["sparse", "rerank", "multi_query"]
            assert all(res.n_hits >= 1 for res in cmp_off.values())

            # Explicit pipeline subset + filter forwarding
            cmp_filtered = compare_retrievers(
                "BM25 FAISS embeddings",
                store,
                client,
                settings=s,
                pipelines=["dense", "sparse", "hybrid"],
                top_k=5,
                doc_filter="alpha_notes.md",
                strategy_filter="markdown",
                min_score=0.0,
            )
            assert list(cmp_filtered.keys()) == ["dense", "sparse", "hybrid"]
            for res in cmp_filtered.values():
                assert res.n_hits >= 1
                assert all(
                    h.chunk.doc_name == "alpha_notes.md" and h.chunk.chunk_strategy == "markdown"
                    for h in res.hits
                )

            # RAGPipeline.compare_retrieval wrapper (both online and offline)
            rag_on = RAGPipeline(store, client, s)
            rag_cmp_on = rag_on.compare_retrieval("FAISS index", top_k=2)
            assert len(rag_cmp_on) == 6

            rag_off = RAGPipeline(store, None, s)
            rag_cmp_off = rag_off.compare_retrieval("E-4021", top_k=2)
            assert list(rag_cmp_off.keys()) == ["sparse", "rerank", "multi_query"]


# ---------------------------------------------------------------------------
# 6. evaluate_retrieval()
# ---------------------------------------------------------------------------
def test_evaluate_retrieval_metrics():
    with tempfile.TemporaryDirectory() as d:
        s = make_settings(Path(d))
        seed_client = FakeClient()
        with VectorStore(s.index_dir, DIM) as store:
            _populate_sample_store(store, seed_client)
            sparse = SparseBM25Retriever(store, None, s)

            # Empty cases -> zeroed RetrievalEvalResult
            empty_res = evaluate_retrieval(sparse, [], top_k=5)
            assert empty_res == RetrievalEvalResult(
                pipeline="sparse",
                n_queries=0,
                hit_rate=0.0,
                mean_recall=0.0,
                mrr=0.0,
                ndcg=0.0,
                avg_latency_ms=0.0,
            )

            # Invalid top_k bounds
            _assert_raises(ValueError, evaluate_retrieval, sparse, [], top_k=0)
            _assert_raises(ValueError, evaluate_retrieval, sparse, [], top_k=101)

            # Controlled synthetic retriever verifying exact HitRate@K, Recall@K, MRR@K, NDCG@K
            all_chunks = store.get_chunks([cid for cid, _ in store.all_texts()])
            by_doc = {c.doc_name: [] for c in all_chunks.values()}
            for c in all_chunks.values():
                by_doc[c.doc_name].append(c)

            c_alpha = by_doc["alpha_notes.md"][0]  # contains E-4021
            c_beta = by_doc["beta_guide.txt"][0]    # embeddings
            c_gamma = by_doc["gamma_spec.md"][0]    # BM25

            class _StubRetriever(BaseRetriever):
                name = "stub"

                def retrieve(self, query: str, top_k: int | None = None, **kwargs) -> list[Hit]:
                    if query == "q1":
                        return [Hit(c_alpha, 0.9, pipeline="stub"), Hit(c_beta, 0.5, pipeline="stub")]
                    if query == "q2":
                        return [Hit(c_beta, 0.8, pipeline="stub"), Hit(c_gamma, 0.6, pipeline="stub")]
                    return [Hit(c_beta, 0.4, pipeline="stub")]

            stub = _StubRetriever(store, None, s)
            cases = [
                # Hit at rank 1, 1/1 expected term -> hit=1, recall=1.0, rr=1.0, ndcg=1.0
                {"query": "q1", "expected_terms": ["E-4021"], "expected_docs": ["alpha_notes.md"]},
                # Hit at rank 2, 1/2 expected terms -> hit=1, recall=0.5, rr=0.5, ndcg=1/log2(3)
                {"query": "q2", "expected_terms": ["BM25", "nonexistent_term"], "expected_docs": ["gamma_spec.md"]},
                # Miss -> hit=0, recall=0.0, rr=0.0, ndcg=0.0
                {"query": "q3", "expected_terms": ["unicorn"], "expected_docs": ["alpha_notes.md"]},
            ]
            ev = evaluate_retrieval(stub, cases, top_k=3)
            assert ev.pipeline == "stub"
            assert ev.n_queries == 3
            assert math.isclose(ev.hit_rate, 2.0 / 3.0, rel_tol=1e-9)
            assert math.isclose(ev.mean_recall, (1.0 + 0.5 + 0.0) / 3.0, rel_tol=1e-9)
            assert math.isclose(ev.mrr, (1.0 + 0.5 + 0.0) / 3.0, rel_tol=1e-9)
            expected_ndcg = (1.0 + (1.0 / math.log2(3)) + 0.0) / 3.0
            assert math.isclose(ev.ndcg, expected_ndcg, rel_tol=1e-9)
            assert ev.avg_latency_ms >= 0.0

            # Real offline sparse evaluation with doc_filter kwarg forwarding
            doc_cases = [{"query": "BM25", "expected_docs": ["gamma_spec.md"]}]
            ev_doc = evaluate_retrieval(sparse, doc_cases, top_k=3, doc_filter="gamma_spec.md")
            assert ev_doc.hit_rate == 1.0 and ev_doc.mean_recall == 1.0 and ev_doc.mrr == 1.0


# ---------------------------------------------------------------------------
# 7. CLI Integration (query.py)
# ---------------------------------------------------------------------------
def test_query_cli_offline_modes():
    with tempfile.TemporaryDirectory() as d:
        s = make_settings(Path(d))
        seed_client = FakeClient()
        with VectorStore(s.index_dir, DIM) as store:
            _populate_sample_store(store, seed_client)

        offline_cmds = [
            (["E-4021", "--pipeline", "sparse", "--retrieve-only"], "alpha_notes.md"),
            (["BM25", "--pipeline", "hybrid", "--alpha", "0.0", "--fusion", "weighted", "--retrieve-only"], "Sources"),
            (["BM25", "--pipeline", "mmr", "--alpha", "0.0", "--lambda-mult", "0.5", "--retrieve-only"], "Sources"),
            (["Reciprocal Rank Fusion", "--pipeline", "rerank", "--retrieve-only"], "rerank="),
            (["BM25 offline scoring", "--pipeline", "multi_query", "--num-queries", "3", "--retrieve-only"], "Sources"),
            (
                [
                    "FAISS",
                    "--pipeline",
                    "sparse",
                    "--doc-filter",
                    "alpha_notes.md",
                    "--strategy-filter",
                    "markdown",
                    "--min-score",
                    "0.0",
                    "--retrieve-only",
                ],
                "alpha_notes.md",
            ),
        ]
        for argv, expected_substr in offline_cmds:
            rc, out, err = _invoke_query_cli(argv, s)
            assert rc == 0, f"argv={argv} failed: rc={rc}, err={err}"
            assert expected_substr in out, f"Expected {expected_substr!r} in output for {argv}: {out}"
            assert "--- Answer ---" not in out

        # Offline --compare
        rc_cmp, out_cmp, err_cmp = _invoke_query_cli(["E-4021", "--compare"], s)
        assert rc_cmp == 0, f"--compare failed: rc={rc_cmp}, err={err_cmp}"
        for p in ("sparse", "rerank", "multi_query"):
            assert p in out_cmp


def test_query_cli_mocked_client_and_error_redaction():
    with tempfile.TemporaryDirectory() as d:
        secret_gem = "AIzaSyFakeSecretKey12345678901234567890"
        secret_sp = "sk-fake-spark-secret-1234567890123456"
        s = make_settings(Path(d), api_key=secret_gem, spark_api_key=secret_sp)
        seed_client = FakeClient()
        with VectorStore(s.index_dir, DIM) as store:
            _populate_sample_store(store, seed_client)

        # Mocked dense --retrieve-only
        c_dense = FakeClient()
        rc, out, err = _invoke_query_cli(["FAISS checksum", "--pipeline", "dense", "--retrieve-only"], s, client=c_dense)
        assert rc == 0, err
        assert "alpha_notes.md" in out and "[dense]" in out
        assert len(c_dense.embed_calls) == 1

        # Mocked --llm-rerank
        c_rr = FakeClient(generate_reply='[{"id": 1, "score": 0.95}]')
        rc_rr, out_rr, err_rr = _invoke_query_cli(
            ["FAISS", "--pipeline", "rerank", "--llm-rerank", "--retrieve-only"], s, client=c_rr
        )
        assert rc_rr == 0, err_rr
        assert "rerank=" in out_rr and len(c_rr.generate_calls) == 1

        # Mocked --llm-expand
        c_mq = FakeClient(generate_reply='["FAISS index search"]')
        rc_mq, out_mq, err_mq = _invoke_query_cli(
            ["FAISS", "--pipeline", "multi_query", "--llm-expand", "--retrieve-only"], s, client=c_mq
        )
        assert rc_mq == 0, err_mq
        assert "Sources" in out_mq and len(c_mq.generate_calls) == 1

        # Mocked full answer mode
        c_ans = FakeClient()
        rc_ans, out_ans, err_ans = _invoke_query_cli(["What is E-4021?", "--pipeline", "hybrid"], s, client=c_ans)
        assert rc_ans == 0, err_ans
        assert "--- Answer ---" in out_ans and "fake answer [1]" in out_ans and "--- Sources ---" in out_ans

        # Mocked online --compare
        c_cmp = FakeClient()
        rc_cmp, out_cmp, err_cmp = _invoke_query_cli(["FAISS", "--compare"], s, client=c_cmp)
        assert rc_cmp == 0, err_cmp
        for p in ("hybrid", "dense", "sparse", "mmr", "rerank", "multi_query"):
            assert p in out_cmp

        # Error handling & secret redaction (both invalid parameter and client failure)
        def failing_client(_settings):
            raise ValueError(f"Auth failed Bearer {secret_sp} using {secret_gem}")

        rc_err, out_err, err_err = _invoke_query_cli(
            ["FAISS", "--pipeline", "dense", "--retrieve-only"], s, client=failing_client
        )
        assert rc_err != 0
        combined = out_err + "\n" + err_err
        assert secret_gem not in combined
        assert secret_sp not in combined
        assert "[REDACTED]" in combined

        # Invalid --alpha triggers clean non-zero exit without leaking secrets
        rc_bad, out_bad, err_bad = _invoke_query_cli(
            ["FAISS", "--pipeline", "hybrid", "--alpha", "1.5", "--retrieve-only"], s, client=FakeClient()
        )
        assert rc_bad != 0
        assert secret_gem not in (out_bad + err_bad)

        # Generation-only Spark config (no embedding key): sparse chat & --compare --llm-rerank work; dense fails cleanly
        s_gen_only = make_settings(
            Path(d),
            llm_provider="spark",
            spark_api_key=secret_sp,
            spark_embed_model="",
            api_key="",
        )
        c_gen_only = FakeClient(generate_reply='[{"id": 1, "score": 0.9}]')
        rc_sp_chat, out_sp_chat, err_sp_chat = _invoke_query_cli(
            ["E-4021", "--pipeline", "sparse"], s_gen_only, client=c_gen_only
        )
        assert rc_sp_chat == 0, err_sp_chat
        assert "--- Answer ---" in out_sp_chat and "alpha_notes.md" in out_sp_chat

        rc_sp_cmp, out_sp_cmp, err_sp_cmp = _invoke_query_cli(
            ["E-4021", "--compare", "--llm-rerank"], s_gen_only, client=c_gen_only
        )
        assert rc_sp_cmp == 0, err_sp_cmp
        for p in ("sparse", "rerank", "multi_query"):
            assert p in out_sp_cmp

        rc_sp_dense, _out_sp_dense, err_sp_dense = _invoke_query_cli(
            ["FAISS", "--pipeline", "dense", "--retrieve-only"], s_gen_only, client=c_gen_only
        )
        assert rc_sp_dense == 1 and "Embedding API key is missing" in err_sp_dense


def test_query_cli_boundary_and_validation_regressions():
    with tempfile.TemporaryDirectory() as d:
        s = make_settings(Path(d))
        seed_client = FakeClient()
        with VectorStore(s.index_dir, DIM) as store:
            _populate_sample_store(store, seed_client)

        # Missing required positional question -> SystemExit(code=2)
        with contextlib.redirect_stderr(io.StringIO()):
            exc = _assert_raises(SystemExit, query_cli.main, [])
        assert exc.code == 2

        # Out-of-range / NaN alpha in --compare offline -> exit code 1
        for bad_alpha in ("-0.5", "nan"):
            rc, _out, err = _invoke_query_cli(["q", "--compare", "--alpha", bad_alpha], s)
            assert rc == 1, f"Expected rc=1 for --alpha {bad_alpha}, got {rc}"
            assert "alpha" in err.lower()

        # --compare with --alpha > 0.0 offline raises ValueError -> exit code 1 even when RETRIEVAL_PIPELINE=sparse
        s_sparse = make_settings(Path(d), retrieval_pipeline="sparse")
        rc_cmp_alpha, _out_cmp_alpha, err_cmp_alpha = _invoke_query_cli(
            ["q", "--compare", "--alpha", "0.5"], s_sparse
        )
        assert rc_cmp_alpha == 1
        assert "embedding" in err_cmp_alpha.lower()

        # --top-k 0 rejected explicitly in both retrieve-only and --compare -> exit code 1
        for argv in (
            ["q", "--pipeline", "sparse", "--top-k", "0", "--retrieve-only"],
            ["q", "--compare", "--top-k", "0"],
        ):
            rc_k0, _out_k0, err_k0 = _invoke_query_cli(argv, s)
            assert rc_k0 == 1, f"Expected rc=1 for {argv}, got {rc_k0}"
            assert "top_k" in err_k0


if __name__ == "__main__":
    tests = [fn for name, fn in list(globals().items()) if name.startswith("test_") and callable(fn)]
    for test_fn in tests:
        test_fn()
    print(f"All {len(tests)} retrieval tests passed [OK]")
