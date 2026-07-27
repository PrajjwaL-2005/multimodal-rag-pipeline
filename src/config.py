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

DEFAULT_RETRIEVAL_K = 3
