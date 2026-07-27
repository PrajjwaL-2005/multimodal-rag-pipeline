"""Shared configuration for the pipeline, sourced from environment variables."""
import os

from dotenv import load_dotenv

load_dotenv()

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

LLM_MODEL = os.getenv("RAG_LLM_MODEL", "gpt-4o")
EMBEDDING_MODEL = os.getenv("RAG_EMBEDDING_MODEL", "text-embedding-3-small")

DEFAULT_PERSIST_DIR = os.getenv("RAG_PERSIST_DIR", "chroma_db")

# unstructured.chunking.title.chunk_by_title parameters
CHUNK_MAX_CHARACTERS = 3000
CHUNK_NEW_AFTER_N_CHARS = 2400
CHUNK_COMBINE_TEXT_UNDER_N_CHARS = 500

# "hi_res" runs layout + OCR models to extract tables and images accurately,
# but is slow. "fast" just pulls the PDF's embedded text layer - use it for
# digitally-native, text-only PDFs where table/image extraction don't matter.
PARTITION_STRATEGY = os.getenv("RAG_PARTITION_STRATEGY", "hi_res")

# How many chunks to summarize concurrently with GPT-4o during ingestion.
SUMMARY_CONCURRENCY = int(os.getenv("RAG_SUMMARY_CONCURRENCY", "5"))

# Hard cap on images sent to the vision model per answer (cost/latency control).
MAX_PROMPT_IMAGES = int(os.getenv("RAG_MAX_PROMPT_IMAGES", "4"))

DEFAULT_RETRIEVAL_K = int(os.getenv("RAG_RETRIEVAL_K", "3"))
RETRIEVAL_CANDIDATES_K = int(os.getenv("RAG_RETRIEVAL_CANDIDATES_K", "20"))

# Reranking: narrow RETRIEVAL_CANDIDATES_K vector-search hits down to
# DEFAULT_RETRIEVAL_K before they go in the prompt. "bge" runs locally
# (no API key); "cohere" calls Cohere's hosted rerank endpoint and needs
# COHERE_API_KEY.
RERANK_PROVIDER = os.getenv("RAG_RERANK_PROVIDER", "bge")
BGE_RERANK_MODEL = os.getenv("RAG_BGE_RERANK_MODEL", "BAAI/bge-reranker-base")
COHERE_API_KEY = os.getenv("COHERE_API_KEY")
COHERE_RERANK_MODEL = os.getenv("RAG_COHERE_RERANK_MODEL", "rerank-english-v3.0")
