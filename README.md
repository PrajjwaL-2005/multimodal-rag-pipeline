# Multimodal RAG Pipeline

## Problem
Answering questions over documents that mix text, tables, and figures (a paper with
architecture diagrams and result tables, say) breaks plain text-chunking RAG: a table's
numbers or a figure's content aren't in the surrounding prose, so a text-only embedding
never retrieves them. This pipeline parses PDFs into text/table/image elements, has a
vision LLM write a searchable summary for any chunk that contains a table or image, and
embeds those summaries - so retrieval works against content that isn't literally text on
the page, while generation still cites back to the original page/chunk.

## Architecture
```mermaid
flowchart LR
    subgraph Ingest["ingest.py (re-runnable)"]
        PDF[PDF] --> Partition["partition_pdf\nfast / hi_res"]
        Partition --> Chunk[chunk_by_title]
        Chunk --> Hash{"content hash\nalready embedded?"}
        Hash -- yes --> Skip[skip]
        Hash -- no --> Summarize["GPT-4o summary\n(async, N concurrent)"]
        Summarize --> Embed[OpenAI embeddings]
        Embed --> Store[(Chroma)]
    end

    subgraph Answer["retrieve.py + generate.py"]
        Query[Question] --> Search["vector search\ntop 20"]
        Store --> Search
        Search --> Rerank["cross-encoder rerank\nbge-reranker-base / Cohere\n-> top 3"]
        Rerank --> Generate["GPT-4o\ncited answer"]
        Generate --> Out["Answer text [1][2]\n+ sources (page, chunk hash)"]
    end
```

## Layout
- `src/ingest.py` - partition a PDF, chunk it, AI-summarize chunks with tables/images, embed into Chroma. Content-hashes each chunk so re-running skips anything already embedded.
- `src/retrieve.py` - load a persisted vector store, vector-search top-20 candidates, rerank down to top-3
- `src/rerank.py` - cross-encoder reranker (BAAI/bge-reranker-base by default, or Cohere rerank)
- `src/generate.py` - generate an answer with inline `[1][2]` citations plus a `sources` list (page number, chunk hash) built from metadata
- `src/eval.py` - run a batch of questions through the pipeline, report answer coverage, export JSON/markdown
- `src/cli.py` - CLI entrypoint (`python -m src.cli ...`) over the above
- `notebooks/demo.ipynb` - thin demo notebook that imports from `src/` and shows the pipeline end to end

## Setup
```bash
pip install -r requirements.txt       # production deps
pip install -r requirements-dev.txt   # + ipykernel, pre-commit
pre-commit install                    # strips notebook outputs before they hit git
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
# Ingest a PDF into a Chroma vector store. Re-running this is cheap: already-embedded
# chunks (by content hash) are skipped, so it only pays for what changed.
python -m src.cli ingest docs/attention-is-all-you-need.pdf

# --strategy fast skips OCR/layout models (quick, text only). Default is hi_res
# (extracts tables/images too, slower). Use fast for text-only, digitally-native PDFs.
python -m src.cli ingest docs/attention-is-all-you-need.pdf --strategy fast

# Ask a question (vector-searches top-20, reranks to top-3, cites sources by default)
python -m src.cli query "What are the two main components of the Transformer architecture?"

# Batch-evaluate a list of questions, writing JSON + a markdown report
python -m src.cli eval synthetic_questions.txt --markdown results/sample_qa.md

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
`--no-rerank` on `query`/`eval` skips this step, and falls back to raw vector-search top-k, useful
for A/B'ing the reranker's effect.

## Eval
`src/eval.py` runs the questions in `synthetic_questions.txt` through retrieve -> generate and
checks the one thing that's checkable without labeled ground truth: did retrieval return
anything, and did generation produce a real answer instead of the "not enough information"
fallback. It's a coverage smoke test, not a precision/recall benchmark - see Known Limitations.

| Run | Questions answered |
|---|---|
| `--no-rerank` (vector search top-3 only) | _run `python -m src.cli eval synthetic_questions.txt --no-rerank` to fill in_ |
| default (vector top-20 -> rerank -> top-3) | _run `python -m src.cli eval synthetic_questions.txt` to fill in_ |

Sample question/answer/citation output: [`results/sample_qa.md`](results/sample_qa.md).

## What I tried that didn't work
- **Notebook as the whole pipeline.** Started as a single exploration notebook with
  everything in module-level cells. Fine for a first pass, but nothing in it was callable
  or testable outside Jupyter, and a reader couldn't tell what was meant to run in
  production versus what was scratch work. Split into `src/` once that became the actual
  problem; the notebook is now a thin consumer of it.
- **`pip freeze` as requirements.txt.** A 213-line freeze of one dev machine, including
  `appnope` (macOS-only - hard-fails `pip install` on Linux CI). Replaced with the ~8
  packages actually imported.
- **Re-embedding everything on every ingestion run.** `Chroma.from_documents` with
  auto-generated IDs meant every re-run re-summarized (GPT-4o) and re-embedded every
  chunk, duplicate rows and all. Fixed by hashing each chunk's content and using the hash
  as its Chroma document ID, checked via `vectorstore.get(ids=...)` before doing any LLM
  work. Tradeoff: the cache is keyed on exact chunk content, so changing chunk-size
  settings or the partition strategy invalidates the whole document silently - there's no
  warning that a config change means a full re-pay.
- **Letting the model self-report citations with no fallback.** Considered relying purely
  on the LLM's inline `[1]` tags for citation metadata. Dropped in favor of building the
  `sources` list from chunk metadata (page number, content hash) in code - retrieval
  already knows exactly which chunks were used, so there's no reason to trust the model's
  bookkeeping over ground truth we already have.
- **`hi_res` partitioning for everything.** Running the layout/OCR models on every PDF
  regardless of content added real latency for documents with no tables or images to
  extract. Added a `fast`/`hi_res` strategy flag instead of trying to auto-classify
  documents up front, since that classification is itself unreliable to do cheaply.

## Known limitations
- Eval is answer-coverage only (retrieved something + didn't hit the fallback message) -
  no labeled relevance judgments, so no real precision/recall/F1.
- Single PDF / single Chroma collection assumption - no multi-tenant namespacing or
  cross-document metadata filtering.
- Citations are chunk-level; a chunk spanning multiple PDF pages is attributed to
  `chunk.metadata.page_number` (the first page unstructured reports for it), not every
  page it touches.
- The chunk-hash cache invalidates on any change to `CHUNK_MAX_CHARACTERS` /
  `CHUNK_NEW_AFTER_N_CHARS` / partition strategy, since those change chunk boundaries and
  therefore hashes - re-running after such a change silently re-processes the whole
  document.
- `--strategy fast` skips image extraction entirely, so no image-grounded answers or
  image citations on that path.
- Single-turn Q&A - no conversation memory or follow-up-question handling.
- The local reranker downloads a ~278M-parameter cross-encoder on first use; no
  warm-start guidance yet for cold-start container deploys.
- No auth or rate limiting on the CLI - not designed to be exposed as a public API as-is.
