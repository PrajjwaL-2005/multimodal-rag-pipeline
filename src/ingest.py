"""Document ingestion: PDF -> partitioned elements -> chunks -> summarized
Documents -> persisted Chroma vector store.
"""
import json
import logging
from typing import Any, Dict, List

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.messages import HumanMessage
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from unstructured.chunking.title import chunk_by_title
from unstructured.partition.pdf import partition_pdf

from src import config

logger = logging.getLogger(__name__)


def partition_document(file_path: str) -> List[Any]:
    """Extract elements (text, tables, images) from a PDF using unstructured."""
    logger.info("Partitioning document: %s", file_path)

    elements = partition_pdf(
        filename=file_path,
        strategy="hi_res",
        infer_table_structure=True,
        extract_image_block_types=["Image"],
        extract_image_block_to_payload=True,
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


def create_ai_enhanced_summary(text: str, tables: List[str], images: List[str]) -> str:
    """Ask a vision-capable LLM for a searchable description of mixed content."""
    try:
        llm = ChatOpenAI(model=config.LLM_MODEL, temperature=0)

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

        response = llm.invoke([HumanMessage(content=message_content)])
        return response.content

    except Exception:
        logger.exception("AI summary failed, falling back to raw text")
        summary = f"{text[:300]}..."
        if tables:
            summary += f" [Contains {len(tables)} table(s)]"
        if images:
            summary += f" [Contains {len(images)} image(s)]"
        return summary


def summarise_chunks(chunks: List[Any]) -> List[Document]:
    """Convert unstructured chunks into LangChain Documents, AI-summarizing
    any chunk that contains a table or an image.
    """
    logger.info("Summarizing %d chunks", len(chunks))
    langchain_documents = []

    for i, chunk in enumerate(chunks):
        content_data = separate_content_types(chunk)
        logger.debug("Chunk %d/%d types=%s", i + 1, len(chunks), content_data["types"])

        if content_data["tables"] or content_data["images"]:
            enhanced_content = create_ai_enhanced_summary(
                content_data["text"], content_data["tables"], content_data["images"]
            )
        else:
            enhanced_content = content_data["text"]

        doc = Document(
            page_content=enhanced_content,
            metadata={
                "original_content": json.dumps(
                    {
                        "raw_text": content_data["text"],
                        "tables_html": content_data["tables"],
                        "images_base64": content_data["images"],
                    }
                )
            },
        )
        langchain_documents.append(doc)

    logger.info("Processed %d chunks", len(langchain_documents))
    return langchain_documents


def export_chunks_to_json(chunks: List[Document], filename: str = "chunks_export.json") -> List[Dict[str, Any]]:
    """Write processed chunks to a JSON file for inspection/debugging."""
    export_data = []
    for i, doc in enumerate(chunks):
        export_data.append(
            {
                "chunk_id": i + 1,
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


def create_vector_store(documents: List[Document], persist_directory: str = config.DEFAULT_PERSIST_DIR) -> Chroma:
    """Embed documents and persist them to a Chroma vector store."""
    embedding_model = OpenAIEmbeddings(model=config.EMBEDDING_MODEL)

    vectorstore = Chroma.from_documents(
        documents=documents,
        embedding=embedding_model,
        persist_directory=persist_directory,
        collection_metadata={"hnsw:space": "cosine"},
    )
    logger.info("Vector store created and saved to %s", persist_directory)
    return vectorstore


def run_ingestion_pipeline(pdf_path: str, persist_directory: str = config.DEFAULT_PERSIST_DIR) -> Chroma:
    """Run partition -> chunk -> summarize -> embed end to end for one PDF."""
    elements = partition_document(pdf_path)
    chunks = create_chunks_by_title(elements)
    summarised_chunks = summarise_chunks(chunks)
    return create_vector_store(summarised_chunks, persist_directory=persist_directory)
