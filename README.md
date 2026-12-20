# Multi-Strategy RAG System (Week 1 Chunking + Week 2 Retrieval Pipelines)

A local-first Retrieval-Augmented Generation (RAG) system supporting **five pluggable chunking strategies** (`fixed`, `recursive`, `sentence`, `markdown`, `semantic`), **six pluggable retrieval pipelines** (`hybrid`, `dense`, `sparse`, `mmr`, `rerank`, `multi_query`), offline **Chunking Lab** and **Retrieval Lab** comparison & evaluation (`HitRate@K`, `Recall@K`, `MRR@K`, `NDCG@K`), and flexible **Gemini Flash** or **Spark / OpenAI-compatible** API configuration.

| Piece | Implementation |
|---|---|
| **Ingestion** | PDF / DOCX / TXT / MD → multi-strategy chunker (`fixed`, `recursive`, `sentence`, `markdown`, `semantic`) → embeddings → persisted |
| **Chunking Lab** | Offline chunking strategy comparison & chunk inspection in CLI (`--compare`, `--dry-run`) and Streamlit UI with zero API keys |
| **Vector DB** | **FAISS** (`IndexIDMap2` + `IndexFlatIP`, cosine) saved to disk, with **SQLite** holding chunks, strategy metadata, and raw vectors (auto-rebuilds FAISS if lost) |
| **Retrieval** | **6 pipelines** (`hybrid`, `dense`, `sparse`, `mmr`, `rerank`, `multi_query`) with metadata/score filters (`doc_filter`, `strategy_filter`, `min_score`) and offline BM25 support |
| **Retrieval Lab** | Side-by-side pipeline comparison (`compare_retrievers`) & IR evaluation (`evaluate_retrieval`: `HitRate@K`, `Recall@K`, `MRR@K`, `NDCG@K`) in CLI (`--compare`) and Streamlit UI |
| **Generation** | Gemini Flash (`gemini-3.5-flash`, `gemini-3.5-flash-lite`) or Spark / OpenAI-compatible endpoints (streaming), grounded answers with `[n]` citations |
| **Frontend** | Streamlit: provider & model configuration, strategy-aware ingestion, retrieval pipeline controls & filters, Chat, **🔬 Retrieval Lab**, and **🧩 Chunking Lab** |

## Architecture

```
            INGESTION                                         QUERY
 file ─► loader ─► chunker strategy                       question ─► sanitize_query ─► (rewrite follow-up)
           (fixed | recursive | sentence | markdown | semantic)            │
                      │                                                    ▼
                      ▼                                     Retrieval Pipeline (filtered by doc / strategy / min_score)
         Embed (RETRIEVAL_DOCUMENT)                         ┌── hybrid      (FAISS + BM25 via RRF or weighted fusion)
                      │                                     ├── dense       (FAISS cosine similarity)
                      ▼                                     ├── sparse      (BM25 lexical, 100% offline)
      SQLite (text+meta+strategy+vectors)                   ├── mmr         (Maximal Marginal Relevance diversity)
      + faiss.index ← data/index/ (persistent)              ├── rerank      (2-stage hybrid + cross-signal / LLM rerank)
                                                            └── multi_query (query variants + batched embed + RRF)
                                                                           │
                                                                           ▼
                                                              top-K hits ─► Gemini / Spark ─► answer + [n] sources
```

## Chunking Strategies (Week 1)

| Strategy | Mechanism | Key Parameters | Best Use Case | API Quota Impact |
|---|---|---|---|---|
| `fixed` | Fixed character-length sliding windows with overlap | `chunk_size`, `chunk_overlap` | Uniform chunk sizes, baseline benchmarking | **1 pass** (final chunks only) |
| `recursive` | Hierarchical separator splitting (`\n\n` → `\n` → `. ` → ` ` → `""`) with overlap | `chunk_size`, `chunk_overlap`, `separators` | General prose, mixed documents, predictable max size | **1 pass** (final chunks only) |
| `sentence` | Sentence-boundary grouping capped by character budget | `sentences_per_chunk`, `sentence_overlap`, `max_chunk_chars` | Clean sentence integrity without mid-sentence cuts | **1 pass** (final chunks only) |
| `markdown` | Code-fence-aware ATX heading splitter with ancestor breadcrumbs | `max_chunk_chars`, `chunk_overlap`, `preserve_headings` | Technical docs, READMEs, structured Markdown notes | **1 pass** (final chunks only) |
| `semantic` | Sliding-window sentence embeddings + cosine-distance percentile breakpoints | `breakpoint_percentile`, `buffer_size`, `min_chunk_chars`, `max_chunk_chars`, `overlap_sentences` | Topic-coherent chunks across long unstructured prose | **2 passes** (sentence windows + final chunks) |

## Retrieval Pipelines (Week 2)

| Pipeline | Mechanism | Key Parameters | Offline Behavior (`client=None`) |
|---|---|---|---|
| `hybrid` | Combines dense FAISS cosine search + sparse BM25 over all chunks | `top_k`, `alpha` (`0.0..1.0`), `fusion` (`rrf` \| `weighted`), `rrf_k`, `candidate_multiplier` | Works offline when `alpha=0.0` (pure BM25) |
| `dense` | Pure semantic vector search via query embedding + FAISS `IndexFlatIP` | `top_k` | Requires an embedding client when index has vectors |
| `sparse` | Pure lexical `BM25Okapi` keyword search with thread-safe incremental token cache | `top_k` | **100% offline** (never calls embedding or LLM APIs; ideal for error codes/IDs) |
| `mmr` | Maximal Marginal Relevance greedy selection over stored float32 embeddings | `top_k`, `lambda_mult` (`0.0..1.0`, default `0.65`), `alpha` (default `1.0`), `candidate_multiplier` | Works offline when `alpha=0.0` |
| `rerank` | Two-stage retrieval: hybrid candidate pool followed by local lexical/bigram/phrase cross-signal scoring (and optional LLM scoring) | `top_k`, `alpha`, `use_llm_rerank` (`False` by default), `candidate_multiplier` | **Graceful offline fallback**: auto-falls back to `alpha=0.0` BM25 candidates + local cross-signal reranking |
| `multi_query` | Expands query into diverse reformulations, batch-embeds variants in 1 API call, and merges rankings with RRF | `top_k`, `num_queries` (`1..6`, default `3`), `alpha`, `use_llm_expansion` (`False` by default), `rrf_k` | **Graceful offline fallback**: uses local query expansion + `alpha=0.0` BM25 RRF fusion |

### Filters, Comparison & Evaluation

- **Metadata & Score Filters** (supported across all 6 pipelines):
  - `doc_filter`: restrict retrieval to one or more indexed document names (`--doc-filter`).
  - `strategy_filter`: restrict retrieval to chunks produced by specific chunking strategies (`--strategy-filter`, case-insensitive).
  - `min_score`: drop hits below a minimum pipeline score threshold (`--min-score`).
- **Query Validation & Safety**: `sanitize_query()` strips ASCII control characters and enforces `MAX_QUERY_CHARS` (default `2000`); `top_k` is bounded to `[1, 100]`, `alpha`/`lambda_mult` to `[0.0, 1.0]`, and `num_queries` to `[1, 6]`.
- **Pipeline Comparison (`compare_retrievers` / `RAGPipeline.compare_retrieval`)**:
  - Runs multiple pipelines on the same query while sharing a single `BM25Index` and a single query embedding call across non-sparse pipelines.
  - Defaults to all 6 pipelines when an embedding client and vectors are present, or `["sparse", "rerank", "multi_query"]` offline (`client=None`).
  - Returns `RetrievalComparison` (`pipeline`, `n_hits`, `latency_ms`, `top_score`, `avg_score`, `unique_docs`, `hits`).
- **Retrieval Evaluation (`evaluate_retrieval`)**:
  - Scores any `BaseRetriever` against benchmark cases (`query`, `expected_terms`, `expected_docs`) and returns `RetrievalEvalResult` with:
    - `HitRate@K` (`hit_rate`): fraction of queries with at least one relevant hit in top-K.
    - `Recall@K` (`mean_recall`): mean fraction of expected terms (or expected docs) covered across top-K hits.
    - `MRR@K` (`mrr`): Mean Reciprocal Rank of the first relevant hit.
    - `NDCG@K` (`ndcg`): Normalized Discounted Cumulative Gain across top-K ranks.
    - `avg_latency_ms`: average per-query retrieval latency in milliseconds.

## Project Layout

```
├── app.py                   # Streamlit frontend (Chat + 🔬 Retrieval Lab + 🧩 Chunking Lab + Provider UI)
├── ingest.py                # CLI: ingest / compare / dry-run / list / delete
├── query.py                 # CLI: ask questions, run retrieval pipelines (--pipeline), compare (--compare)
├── requirements.txt
├── .env.example             # copy to .env
├── rag/
│   ├── config.py            # Settings (env + defaults, Gemini Flash, Spark, chunking & retrieval params)
│   ├── gemini_client.py     # GeminiClient, OpenAICompatibleClient (SparkClient), create_client, redact_secrets
│   ├── loaders.py           # PDF / DOCX / TXT / MD loaders
│   ├── chunking.py          # Chunker protocol, 5 strategies, registry & compare_strategies
│   ├── store.py             # persistent FAISS + SQLite store (metadata filtering, embeddings, schema migration)
│   ├── retrieval.py         # 6 retrieval pipelines, BM25Index, compare_retrievers, evaluate_retrieval
│   └── pipeline.py          # IngestionPipeline (ingest, dry_run, preview, compare), RAGPipeline
├── data/sample/rag_overview.md
├── data/index/              # created on real ingest – persistent FAISS + SQLite
├── data/uploads/            # originals uploaded via the UI
└── tests/
    ├── test_offline.py      # offline integration tests (zero API keys needed)
    ├── test_chunking.py     # unit tests for all 5 chunking strategies
    └── test_retrieval.py    # offline unit & integration tests for all 6 retrieval pipelines, filters, eval & CLI
```

## Setup

**Requirements:** Python 3.10+ and either a Gemini API key (free tier available) or a Spark / OpenAI-compatible API key.

1. **Get an API key**
   - Gemini (free tier): <https://aistudio.google.com/apikey>
   - Or configure a Spark / OpenAI-compatible endpoint (`SPARK_API_KEY`, `SPARK_BASE_URL`, `SPARK_MODEL`).
2. **Create a virtual environment and install dependencies**
   ```bash
   python -m venv .venv
   source .venv/bin/activate          # Windows: .venv\Scripts\activate
   pip install -r requirements.txt
   ```
3. **Configure `.env`**
   ```bash
   cp .env.example .env               # Windows: copy .env.example .env
   # edit .env and set GEMINI_API_KEY=... (and/or SPARK_API_KEY=...)
   ```
   (You can also configure API keys, providers, and models directly in the Streamlit sidebar.)
4. **Verify offline (zero API key required)**
   ```bash
   python tests/test_offline.py
   python tests/test_chunking.py
   python tests/test_retrieval.py
   pytest
   ```
5. **Run the app**
   ```bash
   streamlit run app.py
   ```
   Open <http://localhost:8501> to explore **Chunking Lab (Offline Preview)** and **Retrieval Lab** (for an indexed store) without API keys, or enter an API key in the sidebar to ingest documents and chat.

## Using It

### CLI (`ingest.py` & `query.py`)
```bash
# Offline chunking strategy preview & comparison (no API key, no index files created)
python ingest.py data/sample/rag_overview.md --compare
python ingest.py data/sample --dry-run --strategy recursive --chunk-size 500 --chunk-overlap 50

# Real ingestion (persists to data/index/)
python ingest.py data/sample --strategy markdown
python ingest.py data/sample --strategy fixed --chunk-size 800 --chunk-overlap 100
python ingest.py data/sample --strategy sentence --sentences-per-chunk 4 --sentence-overlap 1
python ingest.py mydoc.pdf --strategy semantic --percentile 85 --force

# Manage indexed documents
python ingest.py --list
python ingest.py --delete rag_overview.md

# Query with specific retrieval pipelines & filters (uses LLM_PROVIDER from .env)
python query.py "How does hybrid retrieval work?" --pipeline hybrid --top-k 5 --alpha 0.5 --fusion rrf
python query.py "How does semantic chunking work?" --pipeline dense --top-k 5
python query.py "Compare chunking trade-offs" --pipeline mmr --lambda-mult 0.65 --top-k 5
python query.py "What is RRF?" --pipeline rerank --llm-rerank --top-k 5
python query.py "How are documents stored?" --pipeline multi_query --num-queries 4 --llm-expand

# Metadata & score filtering
python query.py "BM25 fusion" --pipeline hybrid --doc-filter rag_overview.md --strategy-filter markdown semantic --min-score 0.01

# Offline retrieval (zero API keys required)
python query.py "error E-4021" --pipeline sparse --retrieve-only
python query.py "BM25 keyword search" --pipeline hybrid --alpha 0.0 --retrieve-only
python query.py "RRF fusion" --pipeline mmr --alpha 0.0 --lambda-mult 0.5 --retrieve-only
python query.py "semantic chunking" --pipeline rerank --retrieve-only
python query.py "FAISS SQLite persistence" --pipeline multi_query --num-queries 3 --retrieve-only

# Side-by-side pipeline comparison (works offline for sparse/rerank/multi_query when no key is set)
python query.py "How does hybrid retrieval work?" --compare --top-k 5
```
> If you ingest from the CLI while Streamlit is running, click **↻ Reload index from disk** in the sidebar.

### Streamlit UI
- **API & Model Configuration**: choose `gemini`, `spark`, or `openai_compatible`, select Gemini Flash presets (`gemini-3.5-flash`, `gemini-3.5-flash-lite`, custom) or Spark/OpenAI-compatible credentials + optional embedding model.
- **Ingest documents**: pick a chunking strategy (`semantic`, `recursive`, `markdown`, `sentence`, `fixed`), tune strategy-specific parameters in the expander, and ingest. Changing a file's chunking strategy automatically re-indexes it.
- **Indexed documents**: inspect chunk counts and `[strategy]` tags, or delete documents.
- **Retrieval Controls & Filters (Sidebar)**: select the active retrieval pipeline (`hybrid`, `dense`, `sparse`, `mmr`, `rerank`, `multi_query`), tune pipeline-specific parameters (`alpha`, `fusion`, `lambda_mult`, `num_queries`, LLM rerank/expansion toggles), and filter by `Documents`, `Chunk strategies`, or `Min score`.
- **💬 Chat**: root-level chat interface using the selected retrieval pipeline, follow-up rewriting, and expandable source citations showing pipeline tag, score, dense/BM25 ranks, and optional `rerank_score`.
- **🔬 Retrieval Lab**: switch to Retrieval Lab at the top of the page to:
  - **Compare Pipelines Side-by-Side**: run `compare_retrievers` across selected pipelines (offline-capable for `sparse`, `rerank`, `multi_query`, and `alpha=0.0` configs), view the summary metrics table (`n_hits`, `latency_ms`, `top_score`, `avg_score`, `unique_docs`), and inspect ranked hits side-by-side.
  - **Evaluate Retrieval Quality**: edit benchmark queries with `expected_terms` / `expected_docs` in an interactive table (or import JSON test cases) and run `evaluate_retrieval` to measure `HitRate@K`, `Recall@K`, `MRR@K`, `NDCG@K`, and `avg_latency_ms`.
- **🧩 Chunking Lab (Offline Preview)**: switch to Chunking Lab at the top of the page to compare strategies side-by-side and inspect individual chunks on `data/sample/rag_overview.md`, uploaded files, or pasted text—completely offline without any API key.

## Persistence

Everything lives in `data/index/`:

| File | Role |
|---|---|
| `chunks.db` | SQLite – documents, chunk strategy & params metadata, chunk text, raw embeddings (source of truth) |
| `faiss.index` | FAISS index, written atomically after every ingest/delete |

Existing `chunks.db` databases without `chunk_strategy` / `chunk_params` columns are migrated automatically on startup. If `faiss.index` is missing, corrupted, or out of sync with SQLite it is **rebuilt automatically** from stored vectors.

## Configuration (`.env`)

All configuration fields in `rag/config.py` (`Settings.from_env()`):

| Variable | Default | Notes |
|---|---|---|
| `LLM_PROVIDER` | `gemini` | `gemini`, `spark`, or `openai_compatible` |
| `GEMINI_API_KEY` | – | Required for Gemini generation/embeddings (or fallback embeddings with Spark; `GOOGLE_API_KEY` fallback) |
| `GEMINI_GEN_MODEL` | `gemini-3.5-flash` | e.g. `gemini-3.5-flash`, `gemini-3.5-flash-lite` |
| `GEMINI_EMBED_MODEL` | `gemini-embedding-001` | Gemini embedding model |
| `SPARK_API_KEY` | – | Optional Spark / OpenAI-compatible API key (`OPENAI_API_KEY` fallback) |
| `SPARK_BASE_URL` | `https://spark-api-open.xf-yun.com/v1` | OpenAI-compatible base URL (`OPENAI_BASE_URL` fallback) |
| `SPARK_MODEL` | `lite` | e.g. `lite`, `generalv3.5`, `4.0Ultra` (`OPENAI_MODEL` fallback) |
| `SPARK_EMBED_MODEL` | – | Optional OpenAI-compatible embedding model; blank = use Gemini embeddings |
| `SPARK_ALLOW_PRIVATE_URLS` | `false` | Set `true` only for trusted local endpoints (e.g. Ollama/vLLM) |
| `CHUNK_STRATEGY` | `semantic` | Default strategy: `semantic`, `recursive`, `markdown`, `sentence`, `fixed` |
| `CHUNK_SIZE` | `1000` | Target chunk size in characters (`fixed` / `recursive`) |
| `CHUNK_OVERLAP` | `200` | Overlap in characters (`fixed` / `recursive` / `markdown`) |
| `SENTENCES_PER_CHUNK` | `5` | Sentences per chunk (`sentence`) |
| `SENTENCE_OVERLAP` | `1` | Overlapping sentences (`sentence`) |
| `BREAKPOINT_PERCENTILE` | `90.0` | Semantic distance percentile threshold |
| `BUFFER_SIZE` | `1` | Neighbouring sentences merged when embedding each sentence |
| `MIN_CHUNK_CHARS` / `MAX_CHUNK_CHARS` | `300` / `1800` | Min/max chunk character limits |
| `OVERLAP_SENTENCES` | `1` | Overlapping sentences for `semantic` chunking |
| `RETRIEVAL_PIPELINE` | `hybrid` | Default pipeline: `hybrid`, `dense`, `sparse`, `mmr`, `rerank`, `multi_query` |
| `TOP_K` | `5` | Default chunks returned (`1..100`) |
| `FUSION` | `rrf` | Hybrid fusion mode: `rrf` or `weighted` |
| `ALPHA` | `0.5` | Dense vs. BM25 weight (`1.0` = dense only, `0.0` = BM25 only) |
| `RRF_K` | `60` | Reciprocal Rank Fusion smoothing constant |
| `CANDIDATE_MULTIPLIER` | `4` | Stage-1 candidate pool multiplier |
| `MMR_LAMBDA` | `0.65` | MMR relevance/diversity balance (`0.0..1.0`) |
| `MULTI_QUERY_COUNT` | `3` | Number of query reformulations for `multi_query` (`1..6`) |
| `MAX_QUERY_CHARS` | `2000` | Maximum allowed query length after control-char stripping |
| `EMBED_DIM` | `768` | **Changing requires deleting `data/index/` and re-ingesting.** |
| `EMBED_BATCH_SIZE` / `EMBED_MIN_INTERVAL` | `32` / `0.7` | Embedding batch size and free-tier throttle interval |
| `MAX_RETRIES` | `6` | Max retries for rate-limited / transient API calls |
| `DATA_DIR` | `./data` | Location of `index/` and `uploads/` |
| `MAX_FILE_BYTES` / `MAX_PDF_PAGES` | `52428800` / `1000` | Per-file size cap (50 MiB) and max PDF pages |
| `MAX_RESPONSE_BYTES` | `16777216` | HTTP response byte cap (16 MiB) |

## Verification

All unit and integration tests run offline with zero API keys:

```bash
python tests/test_offline.py
python tests/test_chunking.py
python tests/test_retrieval.py
pytest
```

On Windows with the project virtual environment:
```powershell
.venv\Scripts\python.exe tests\test_offline.py
.venv\Scripts\python.exe tests\test_chunking.py
.venv\Scripts\python.exe tests\test_retrieval.py
.venv\Scripts\python.exe -m pytest tests
```

## Troubleshooting

| Problem | Fix |
|---|---|
| `429 RESOURCE_EXHAUSTED` persists | Switch to `gemini-3.5-flash-lite`, use a 1-pass chunker (`recursive`/`markdown`), or wait for quota reset. |
| `404 model not found` | Set `GEMINI_GEN_MODEL` / `SPARK_MODEL` to a currently available model ID. |
| "Existing index was built with EMBED_DIM=…" | Match `EMBED_DIM` to the old value, or delete `data/index/` and re-ingest. |
| `dense` retrieval fails without API key | Use `--pipeline sparse` or `--alpha 0.0` with `--retrieve-only` for offline retrieval. |
| PDF yields "empty" | It is likely a scanned image PDF – run OCR first (e.g. `ocrmypdf`). |
| `faiss` install fails | Use Python 3.10–3.12 and `pip install faiss-cpu`. |
