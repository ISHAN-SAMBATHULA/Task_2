from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")


@dataclass(frozen=True)
class Settings:
    # --- Gemini ---
    api_key: str = ""
    embed_model: str = "gemini-embedding-001"
    gen_model: str = "gemini-3.5-flash"
    embed_dim: int = 768
    embed_batch_size: int = 32
    embed_min_interval: float = 0.7  # seconds between embedding calls (free-tier friendly)
    max_retries: int = 6

    # --- Provider / Spark & OpenAI-compatible ---
    llm_provider: str = "gemini"       # "gemini" | "spark" | "openai_compatible"
    spark_api_key: str = ""
    spark_base_url: str = "https://spark-api-open.xf-yun.com/v1"
    spark_model: str = "lite"
    spark_embed_model: str = ""
    allow_private_urls: bool = False
    max_response_bytes: int = 16 * 1024 * 1024  # 16 MiB cap on HTTP responses

    # --- Storage & safety limits ---
    data_dir: Path = BASE_DIR / "data"
    max_file_bytes: int = 50 * 1024 * 1024      # 50 MiB cap per ingested file
    max_pdf_pages: int = 1000                   # page limit to avoid PDF DoS

    # --- Chunking ---
    chunk_strategy: str = "semantic"
    chunk_size: int = 1000
    chunk_overlap: int = 200
    sentences_per_chunk: int = 5
    sentence_overlap: int = 1

    # --- Semantic chunking ---
    breakpoint_percentile: float = 90.0  # split where sentence-to-sentence distance is in top (100-p)%
    buffer_size: int = 1                 # neighbouring sentences merged when embedding each sentence
    min_chunk_chars: int = 300
    max_chunk_chars: int = 1800
    overlap_sentences: int = 1

    # --- Retrieval ---
    retrieval_pipeline: str = "hybrid"  # "hybrid" | "dense" | "sparse" | "mmr" | "rerank" | "multi_query"
    top_k: int = 5
    fusion: str = "rrf"        # "rrf" | "weighted"
    alpha: float = 0.5         # 1.0 = dense only, 0.0 = BM25 only
    rrf_k: int = 60
    candidate_multiplier: int = 4
    mmr_lambda: float = 0.65
    multi_query_count: int = 3
    max_query_chars: int = 2000

    @property
    def index_dir(self) -> Path:
        return self.data_dir / "index"

    @property
    def uploads_dir(self) -> Path:
        return self.data_dir / "uploads"

    def has_generation_key(self) -> bool:
        provider = self.llm_provider.strip().lower()
        if provider == "gemini":
            return bool(self.api_key)
        if provider in ("spark", "openai_compatible"):
            return bool(self.spark_api_key)
        return False

    def has_embedding_key(self) -> bool:
        provider = self.llm_provider.strip().lower()
        return bool(self.api_key) or (
            provider != "gemini" and bool(self.spark_api_key and self.spark_embed_model)
        )

    @classmethod
    def from_env(cls) -> "Settings":
        data_dir = Path(os.getenv("DATA_DIR") or str(BASE_DIR / "data"))
        if not data_dir.is_absolute():
            data_dir = (BASE_DIR / data_dir).resolve()
        return cls(
            api_key=os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY") or "",
            embed_model=os.getenv("GEMINI_EMBED_MODEL") or cls.embed_model,
            gen_model=os.getenv("GEMINI_GEN_MODEL") or cls.gen_model,
            embed_dim=int(os.getenv("EMBED_DIM") or cls.embed_dim),
            embed_batch_size=int(os.getenv("EMBED_BATCH_SIZE") or cls.embed_batch_size),
            embed_min_interval=float(os.getenv("EMBED_MIN_INTERVAL") or cls.embed_min_interval),
            max_retries=int(os.getenv("MAX_RETRIES") or cls.max_retries),
            llm_provider=(os.getenv("LLM_PROVIDER") or cls.llm_provider).strip().lower(),
            spark_api_key=os.getenv("SPARK_API_KEY") or os.getenv("OPENAI_API_KEY") or cls.spark_api_key,
            spark_base_url=os.getenv("SPARK_BASE_URL") or os.getenv("OPENAI_BASE_URL") or cls.spark_base_url,
            spark_model=os.getenv("SPARK_MODEL") or os.getenv("OPENAI_MODEL") or cls.spark_model,
            spark_embed_model=os.getenv("SPARK_EMBED_MODEL") or cls.spark_embed_model,
            allow_private_urls=(os.getenv("SPARK_ALLOW_PRIVATE_URLS", "").strip().lower() in ("1", "true", "yes")),
            max_response_bytes=int(os.getenv("MAX_RESPONSE_BYTES") or cls.max_response_bytes),
            data_dir=data_dir,
            max_file_bytes=int(os.getenv("MAX_FILE_BYTES") or cls.max_file_bytes),
            max_pdf_pages=int(os.getenv("MAX_PDF_PAGES") or cls.max_pdf_pages),
            chunk_strategy=(os.getenv("CHUNK_STRATEGY") or cls.chunk_strategy).strip().lower(),
            chunk_size=int(os.getenv("CHUNK_SIZE") or cls.chunk_size),
            chunk_overlap=int(os.getenv("CHUNK_OVERLAP") or cls.chunk_overlap),
            sentences_per_chunk=int(os.getenv("SENTENCES_PER_CHUNK") or cls.sentences_per_chunk),
            sentence_overlap=int(os.getenv("SENTENCE_OVERLAP") or cls.sentence_overlap),
            breakpoint_percentile=float(os.getenv("BREAKPOINT_PERCENTILE") or cls.breakpoint_percentile),
            buffer_size=int(os.getenv("BUFFER_SIZE") or cls.buffer_size),
            min_chunk_chars=int(os.getenv("MIN_CHUNK_CHARS") or cls.min_chunk_chars),
            max_chunk_chars=int(os.getenv("MAX_CHUNK_CHARS") or cls.max_chunk_chars),
            overlap_sentences=int(os.getenv("OVERLAP_SENTENCES") or cls.overlap_sentences),
            retrieval_pipeline=(os.getenv("RETRIEVAL_PIPELINE") or cls.retrieval_pipeline).strip().lower(),
            top_k=int(os.getenv("TOP_K") or cls.top_k),
            fusion=(os.getenv("FUSION") or cls.fusion).strip().lower(),
            alpha=float(os.getenv("ALPHA") or cls.alpha),
            rrf_k=int(os.getenv("RRF_K") or cls.rrf_k),
            candidate_multiplier=int(os.getenv("CANDIDATE_MULTIPLIER") or cls.candidate_multiplier),
            mmr_lambda=float(os.getenv("MMR_LAMBDA") or cls.mmr_lambda),
            multi_query_count=int(os.getenv("MULTI_QUERY_COUNT") or cls.multi_query_count),
            max_query_chars=int(os.getenv("MAX_QUERY_CHARS") or cls.max_query_chars),
        )
