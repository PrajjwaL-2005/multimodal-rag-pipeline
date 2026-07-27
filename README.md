## Overview
This project implements a multi-modal Retrieval-Augmented Generation (RAG) pipeline
that retrieves relevant context from unstructured documents before generating answers
using an LLM. It parses PDFs (text, tables, and images), embeds them into a vector
store, and answers questions grounded in the retrieved content.

## Layout
- `src/ingest.py` - partition a PDF, chunk it, AI-summarize chunks with tables/images, embed into Chroma
- `src/retrieve.py` - load a persisted vector store, vector-search top-20 candidates, rerank down to top-3
- `src/rerank.py` - cross-encoder reranker (BAAI/bge-reranker-base by default, or Cohere rerank)
- `src/generate.py` - generate a grounded answer from retrieved chunks
- `src/eval.py` - run a batch of questions through the pipeline and report answer coverage
- `src/cli.py` - CLI entrypoint (`python -m src.cli ...`) over the above
- `notebooks/demo.ipynb` - thin demo notebook that imports from `src/` and shows the pipeline end to end

## Setup
```bash
pip install -r requirements.txt       # production deps
pip install -r requirements-dev.txt   # + ipykernel, to run notebooks/demo.ipynb
```

You'll also need these system packages (not installable via pip):
- **poppler-utils** - PDF parsing
- **tesseract-ocr** - OCR for scanned/image text
- **libmagic** - file type detection

```bash
# Debian/Ubuntu
apt-get install poppler-utils tesseract-ocr libmagic-dev
# macOS
brew install poppler tesseract libmagic
```

Set `OPENAI_API_KEY` in a `.env` file at the project root.

## Usage
```bash
# Ingest a PDF into a Chroma vector store
python -m src.cli ingest docs/attention-is-all-you-need.pdf

# Ask a question (vector-searches top-20, reranks to top-3 by default)
python -m src.cli query "What are the two main components of the Transformer architecture?"

# Batch-evaluate a list of questions (checks retrieval + non-empty grounded answers)
python -m src.cli eval synthetic_questions.txt

# Compare with/without the reranker on the same questions
python -m src.cli eval synthetic_questions.txt --output eval_reranked.json
python -m src.cli eval synthetic_questions.txt --no-rerank --output eval_baseline.json
```

## Reranking
Retrieval is two-stage: vector search pulls the top 20 candidates (`RAG_RETRIEVAL_CANDIDATES_K`),
then a cross-encoder reranks them down to the top 3 (`RAG_RETRIEVAL_K`) that actually go in the
prompt. Default backend is a local `BAAI/bge-reranker-base` cross-encoder (no API key required).
To use Cohere's hosted rerank instead:
```bash
pip install cohere
export RAG_RERANK_PROVIDER=cohere
export COHERE_API_KEY=...
```
`--no-rerank` on `query`/`eval` skips this step and falls back to raw vector-search top-k, useful
for A/B'ing the reranker's effect.

## Key Concepts
- Retrieval-Augmented Generation (RAG)
- Document ingestion using Unstructured.io
- Semantic search using vector embeddings
- Context-grounded answer generation

## Tech Stack
- Python
- LangChain
- Unstructured.io
- ChromaDB
- OpenAI

## What I Learned
- How retrieval quality directly affects LLM output
- Why chunking and document structure matter in RAG
- How to reduce hallucination using prompt constraints
