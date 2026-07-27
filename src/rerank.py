"""Cross-encoder reranking: narrow a wide vector-search candidate set down
to the few chunks actually worth putting in the generation prompt.

Two backends, chosen via config.RERANK_PROVIDER (RAG_RERANK_PROVIDER):
- "bge" (default): local BAAI/bge-reranker-base cross-encoder, no API key.
- "cohere": Cohere's hosted rerank endpoint, needs COHERE_API_KEY.
"""
import logging
from functools import lru_cache
from typing import List

from langchain_core.documents import Document

from src import config

logger = logging.getLogger(__name__)


@lru_cache(maxsize=1)
def _bge_model():
    from sentence_transformers import CrossEncoder

    return CrossEncoder(config.BGE_RERANK_MODEL)


def _rerank_bge(query: str, documents: List[Document], top_n: int) -> List[Document]:
    model = _bge_model()
    pairs = [(query, doc.page_content) for doc in documents]
    scores = model.predict(pairs)
    ranked = sorted(zip(documents, scores), key=lambda pair: pair[1], reverse=True)
    return [doc for doc, _ in ranked[:top_n]]


def _rerank_cohere(query: str, documents: List[Document], top_n: int) -> List[Document]:
    import cohere

    client = cohere.Client(config.COHERE_API_KEY)
    response = client.rerank(
        model=config.COHERE_RERANK_MODEL,
        query=query,
        documents=[doc.page_content for doc in documents],
        top_n=top_n,
    )
    return [documents[result.index] for result in response.results]


def rerank(query: str, documents: List[Document], top_n: int = config.DEFAULT_RETRIEVAL_K) -> List[Document]:
    """Rerank `documents` by relevance to `query`, returning the top_n."""
    if not documents:
        return documents

    if config.RERANK_PROVIDER == "cohere":
        reranked = _rerank_cohere(query, documents, top_n)
    else:
        reranked = _rerank_bge(query, documents, top_n)

    logger.info(
        "Reranked %d candidates -> top %d (provider=%s)",
        len(documents),
        len(reranked),
        config.RERANK_PROVIDER,
    )
    return reranked
