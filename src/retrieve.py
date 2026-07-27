"""Retrieval: load a persisted Chroma vector store, fetch a wide candidate
set by vector similarity, then rerank it down to the chunks worth keeping.
"""
import logging
from typing import List

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_openai import OpenAIEmbeddings

from src import config
from src.rerank import rerank as rerank_documents

logger = logging.getLogger(__name__)


def load_vector_store(persist_directory: str = config.DEFAULT_PERSIST_DIR) -> Chroma:
    """Open an existing Chroma vector store created by src.ingest."""
    embedding_model = OpenAIEmbeddings(model=config.EMBEDDING_MODEL)
    return Chroma(persist_directory=persist_directory, embedding_function=embedding_model)


def retrieve_candidates(vectorstore: Chroma, query: str, k: int = config.RETRIEVAL_CANDIDATES_K) -> List[Document]:
    """Raw vector-similarity search, before reranking."""
    retriever = vectorstore.as_retriever(search_kwargs={"k": k})
    chunks = retriever.invoke(query)
    logger.info("Vector search retrieved %d candidates for query: %s", len(chunks), query)
    return chunks


def retrieve(
    vectorstore: Chroma,
    query: str,
    k: int = config.DEFAULT_RETRIEVAL_K,
    candidate_k: int = config.RETRIEVAL_CANDIDATES_K,
    use_reranker: bool = True,
) -> List[Document]:
    """Fetch `candidate_k` chunks by vector similarity, then rerank down to `k`.

    Set use_reranker=False to fall back to plain vector-similarity top-k
    (e.g. to A/B the reranker's effect on answer quality).
    """
    candidates = retrieve_candidates(vectorstore, query, k=candidate_k)

    if not use_reranker:
        return candidates[:k]

    return rerank_documents(query, candidates, top_n=k)
