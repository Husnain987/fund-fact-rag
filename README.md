# fund-rag

A small Python retrieval-augmented generation (RAG) project for answering questions over mutual fund and ETF fact sheet PDFs.

## Project overview

This repository implements a step-by-step RAG pipeline without LangChain or LlamaIndex. It uses:
- `pdfplumber` for PDF extraction
- local Chroma embeddings for similarity search
- `anthropic` for Claude Haiku 4.5 as the answer generation model
- `Streamlit` for a lightweight interactive UI

The system is benchmarked against a no-retrieval baseline using a hand-labeled question set.

## Architecture

1. `src/01_chunk.py`
   - Extracts text from each PDF in `data/pdfs/`
   - Splits text into ~500-token chunks with ~50-token overlap
   - Writes chunk metadata and text to `data/chunks.jsonl`

2. `src/02_embed_index.py`
   - Loads `data/chunks.jsonl`
   - Embeds chunk text with Chroma's local embedding model
   - Stores vectors in a persistent Chroma collection under `data/chroma/`

3. `src/03_rag_query.py`
   - Embeds a question and retrieves the top 4 relevant chunks from Chroma
   - Builds a context-only prompt for Claude
   - Returns a RAG answer with citations to the source `doc_id`

4. `src/04_baseline_query.py`
   - Sends the same question to Claude without any retrieved context
   - Provides a no-retrieval baseline answer for comparison

5. `src/05_evaluate.py`
   - Loads `data/eval/questions.csv`
   - Runs both the RAG and baseline pipelines on each question
   - Uses Claude to judge answer correctness against human-labeled ground truth
   - Computes retrieval recall@4
   - Writes detailed results to `outputs/evaluation.csv`

6. `app.py`
   - Streamlit UI for entering questions
   - Displays the RAG answer, retrieved chunks, and optional baseline comparison

## Setup

1. Create a Python virtual environment and install dependencies:

```bash
python -m venv .venv
. .venv/bin/activate
pip install -r requirements.txt
```

2. Create a local environment file:

```bash
cp .env.example .env
```

3. Add your Anthropic API key to `.env`:

```text
ANTHROPIC_API_KEY=your_anthropic_api_key_here
```

4. Ensure your PDF fact sheets are placed in `data/pdfs/`.

## Running the pipeline

### Phase 1: Chunk extraction

```bash
. .venv/bin/activate
.venv/bin/python src/01_chunk.py
```

### Phase 2: Embedding and indexing

```bash
. .venv/bin/activate
.venv/bin/python src/02_embed_index.py
```

### Phase 3: RAG query

```bash
. .venv/bin/activate
.venv/bin/python src/03_rag_query.py "What is the expense ratio of the fund?"
```

### Phase 4: Baseline query

```bash
. .venv/bin/activate
.venv/bin/python src/04_baseline_query.py "What is the expense ratio of the fund?"
```

### Phase 5: Evaluation

Create `data/eval/questions.csv` with these columns:
- `question`
- `ground_truth_answer`
- `source_doc_id`

Then run:

```bash
. .venv/bin/activate
.venv/bin/python src/05_evaluate.py
```

### Phase 6: Streamlit app

```bash
. .venv/bin/activate
streamlit run app.py
```

## Notes

- The `.env` file is gitignored, as are the PDF source files and generated Chroma data.
- The local Chroma embedding model avoids extra external embedding API keys.
- The RAG prompt is intentionally strict: it must answer only from provided context or return `not found in documents`.

## Placeholder results

| Metric | Value |
|---|---|
| RAG accuracy | TBD |
| Baseline accuracy | TBD |
| Retrieval recall@4 | TBD |

## Expected files

- `data/chunks.jsonl`
- `data/chroma/`
- `data/eval/questions.csv`
- `outputs/evaluation.csv`

## Interview talking points

- Explicit chunking gives clear control over context size and overlap.
- Chroma is used without LangChain to show the retrieval logic directly.
- The baseline confirms whether retrieval actually improves Claude’s answers.
- The Streamlit app makes the project interactive and easy to demo.
