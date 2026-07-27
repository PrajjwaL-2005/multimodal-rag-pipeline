"""Document ingestion: PDF -> partitioned elements -> chunks -> summarized
Documents -> persisted Chroma vector store.

Re-running this on the same PDF is cheap: each chunk's content is hashed,
that hash is used as its Chroma document ID, and any hash already present
in the store is skipped entirely - no re-summarizing (GPT-4o) and no
re-embedding. Only genuinely new/changed chunks get processed, and those
are summarized concurrently via asyncio instead of one at a time.
"""
import asyncio
import hashlib
import json
import logging
from typing import Any, Dict, List, Tuple

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.messages import HumanMessage
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from unstructured.chunking.title import chunk_by_title
from unstructured.partition.pdf import partition_pdf

from src import config

logger = logging.getLogger(__name__)


def partition_document(file_path: str, strategy: str = config.PARTITION_STRATEGY) -> List[Any]:
    """Extract elements (text, tables, images) from a PDF using unstructured.

    strategy="hi_res" runs layout/OCR models for accurate table and image
    extraction, but is slow. strategy="fast" just reads the PDF's embedded
    text layer - no OCR, no image extraction - and is much quicker for
    text-only, digitally-native PDFs.
    """
    logger.info("Partitioning document (strategy=%s): %s", strategy, file_path)

    elements = partition_pdf(
        filename=file_path,
        strategy=strategy,
        infer_table_structure=strategy == "hi_res",
        extract_image_block_types=["Image"] if strategy == "hi_res" else [],
        extract_image_block_to_payload=strategy == "hi_res",
    )

    logger.info("Extracted %d elements", len(elements))
    return elements


def create_chunks_by_title(elements: List[Any]) -> List[Any]:
    """Group elements into title-bounded chunks."""
    chunks = chunk_by_title(
        elements,
        max_characters=config.CHUNK_MAX_CHARACTERS,
        new_after_n_chars=config.CHUNK_NEW_AFTER_N_CHARS,
        combine_text_under_n_chars=config.CHUNK_COMBINE_TEXT_UNDER_N_CHARS,
    )
    logger.info("Created %d chunks", len(chunks))
    return chunks


def separate_content_types(chunk: Any) -> Dict[str, Any]:
    """Split a chunk's original elements into text, tables, and images."""
    content_data: Dict[str, Any] = {
        "text": chunk.text,
        "tables": [],
        "images": [],
        "types": ["text"],
        "page_number": getattr(chunk.metadata, "page_number", None) if hasattr(chunk, "metadata") else None,
    }

    if hasattr(chunk, "metadata") and hasattr(chunk.metadata, "orig_elements"):
        for element in chunk.metadata.orig_elements:
            element_type = type(element).__name__

            if element_type == "Table":
                content_data["types"].append("table")
                table_html = getattr(element.metadata, "text_as_html", element.text)
                content_data["tables"].append(table_html)
            elif element_type == "Image":
                if hasattr(element, "metadata") and hasattr(element.metadata, "image_base64"):
                    content_data["types"].append("image")
                    content_data["images"].append(element.metadata.image_base64)

    content_data["types"] = list(set(content_data["types"]))
    return content_data


def _chunk_hash(content_data: Dict[str, Any]) -> str:
    """A stable content hash, used as the chunk's Chroma document ID.

    Re-ingesting the same PDF reproduces the same hashes, so already-stored
    chunks are recognized and skipped instead of being re-summarized/re-embedded.
    """
    payload = json.dumps(
        {
            "text": content_data["text"],
            "tables": content_data["tables"],
            "images": content_data["images"],
        },
        sort_keys=True,
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _prepare_chunks(chunks: List[Any]) -> List[Tuple[Dict[str, Any], str]]:
    """Extract content + a stable content hash for each chunk."""
    return [(content_data, _chunk_hash(content_data)) for content_data in map(separate_content_types, chunks)]


async def _create_ai_enhanced_summary_async(llm: ChatOpenAI, text: str, tables: List[str], images: List[str]) -> str:
    """Ask a vision-capable LLM for a searchable description of mixed content."""
    try:
        prompt_text = f"""You are creating a searchable description for document content retrieval.

        CONTENT TO ANALYZE:
        TEXT CONTENT:
        {text}

        """

        if tables:
            prompt_text += "TABLES:\n"
            for i, table in enumerate(tables):
                prompt_text += f"Table {i + 1}:\n{table}\n\n"

            prompt_text += """
            YOUR TASK:
            Generate a comprehensive, searchable description that covers:

            1. Key facts, numbers, and data points from text and tables
            2. Main topics and concepts discussed
            3. Questions this content could answer
            4. Visual content analysis (charts, diagrams, patterns in images)
            5. Alternative search terms users might use

            Make it detailed and searchable - prioritize findability over brevity.

            SEARCHABLE DESCRIPTION:"""

        message_content: List[Dict[str, Any]] = [{"type": "text", "text": prompt_text}]
        for image_base64 in images:
            message_content.append(
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:image/jpeg;base64,{image_base64}"},
                }
            )

        response = await llm.ainvoke([HumanMessage(content=message_content)])
        return response.content

    except Exception:
        logger.exception("AI summary failed, falling back to raw text")
        summary = f"{text[:300]}..."
        if tables:
            summary += f" [Contains {len(tables)} table(s)]"
        if images:
            summary += f" [Contains {len(images)} image(s)]"
        return summary


async def summarise_chunks_async(
    records: List[Tuple[Dict[str, Any], str]], concurrency: int = config.SUMMARY_CONCURRENCY
) -> List[Document]:
    """Summarize (content_data, chunk_hash) records into LangChain Documents,
    AI-summarizing any chunk with a table or image, up to `concurrency` at once.
    """
    llm = ChatOpenAI(model=config.LLM_MODEL, temperature=0)
    semaphore = asyncio.Semaphore(concurrency)

    async def process(content_data: Dict[str, Any], chunk_hash: str) -> Document:
        if content_data["tables"] or content_data["images"]:
            async with semaphore:
                enhanced_content = await _create_ai_enhanced_summary_async(
                    llm, content_data["text"], content_data["tables"], content_data["images"]
                )
        else:
            enhanced_content = content_data["text"]

        metadata: Dict[str, Any] = {
            "chunk_hash": chunk_hash,
            "original_content": json.dumps(
                {
                    "raw_text": content_data["text"],
                    "tables_html": content_data["tables"],
                    "images_base64": content_data["images"],
                }
            ),
        }
        if content_data.get("page_number") is not None:
            metadata["page_number"] = content_data["page_number"]

        return Document(page_content=enhanced_content, metadata=metadata)

    logger.info("Summarizing %d new chunk(s), concurrency=%d", len(records), concurrency)
    documents = await asyncio.gather(*(process(content_data, chunk_hash) for content_data, chunk_hash in records))
    logger.info("Processed %d chunks", len(documents))
    return list(documents)


def summarise_chunks(records: List[Tuple[Dict[str, Any], str]], concurrency: int = config.SUMMARY_CONCURRENCY) -> List[Document]:
    """Sync wrapper around summarise_chunks_async, for non-async callers."""
    return asyncio.run(summarise_chunks_async(records, concurrency=concurrency))


def export_chunks_to_json(chunks: List[Document], filename: str = "chunks_export.json") -> List[Dict[str, Any]]:
    """Write processed chunks to a JSON file for inspection/debugging."""
    export_data = []
    for i, doc in enumerate(chunks):
        export_data.append(
            {
                "chunk_id": i + 1,
                "chunk_hash": doc.metadata.get("chunk_hash"),
                "page_number": doc.metadata.get("page_number"),
                "enhanced_content": doc.page_content,
                "metadata": {
                    "original_content": json.loads(doc.metadata.get("original_content", "{}"))
                },
            }
        )

    with open(filename, "w", encoding="utf-8") as f:
        json.dump(export_data, f, indent=2, ensure_ascii=False)

    logger.info("Exported %d chunks to %s", len(export_data), filename)
    return export_data


def open_vector_store(persist_directory: str) -> Chroma:
    embedding_model = OpenAIEmbeddings(model=config.EMBEDDING_MODEL)
    return Chroma(
        persist_directory=persist_directory,
        embedding_function=embedding_model,
        collection_metadata={"hnsw:space": "cosine"},
    )


def _existing_hashes(vectorstore: Chroma, hashes: List[str]) -> set:
    """Which of these content hashes are already stored as document IDs."""
    if not hashes:
        return set()
    result = vectorstore.get(ids=hashes)
    return set(result.get("ids", []))


def run_ingestion_pipeline(
    pdf_path: str,
    persist_directory: str = config.DEFAULT_PERSIST_DIR,
    strategy: str = config.PARTITION_STRATEGY,
) -> Chroma:
    """Run partition -> chunk -> summarize -> embed end to end for one PDF,
    skipping any chunk whose content hash is already in the vector store.
    """
    elements = partition_document(pdf_path, strategy=strategy)
    chunks = create_chunks_by_title(elements)
    records = _prepare_chunks(chunks)

    vectorstore = open_vector_store(persist_directory)
    existing = _existing_hashes(vectorstore, [chunk_hash for _, chunk_hash in records])
    new_records = [(content_data, chunk_hash) for content_data, chunk_hash in records if chunk_hash not in existing]

    logger.info(
        "%d/%d chunks already embedded, summarizing %d new chunk(s)",
        len(records) - len(new_records),
        len(records),
        len(new_records),
    )

    if not new_records:
        return vectorstore

    new_documents = summarise_chunks(new_records)
    ids = [doc.metadata["chunk_hash"] for doc in new_documents]
    vectorstore.add_documents(new_documents, ids=ids)
    logger.info("Added %d new chunk(s) to %s", len(new_documents), persist_directory)
    return vectorstore
