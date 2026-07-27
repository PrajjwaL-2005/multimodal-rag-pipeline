"""Retrieval: load a persisted Chroma vector store and fetch relevant chunks."""
import logging
from typing import List

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_openai import OpenAIEmbeddings

from src import config

logger = logging.getLogger(__name__)


def load_vector_store(persist_directory: str = config.DEFAULT_PERSIST_DIR) -> Chroma:
    """Open an existing Chroma vector store created by src.ingest."""
    embedding_model = OpenAIEmbeddings(model=config.EMBEDDING_MODEL)
    return Chroma(persist_directory=persist_directory, embedding_function=embedding_model)


def retrieve(vectorstore: Chroma, query: str, k: int = config.DEFAULT_RETRIEVAL_K) -> List[Document]:
    """Return the top-k chunks most relevant to the query."""
    retriever = vectorstore.as_retriever(search_kwargs={"k": k})
    chunks = retriever.invoke(query)
    logger.info("Retrieved %d chunks for query: %s", len(chunks), query)
    return chunks
