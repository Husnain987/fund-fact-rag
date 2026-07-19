# fund-rag

A retrieval-augmented generation (RAG) system for answering questions over mutual fund and ETF fact sheet PDFs, benchmarked against a no-retrieval baseline and scored on a hand-labeled ground-truth question set.

## Project overview

This repository implements a step-by-step RAG pipeline without LangChain or LlamaIndex. It uses:
- `pdfplumber` for PDF extraction
- local Chroma embeddings for similarity search
- `anthropic` for Claude Haiku 4.5 as the answer generation model
- `Streamlit` for a lightweight interactive UI

The system is benchmarked against a no-retrieval baseline using a hand-labeled question set.

## Results

Evaluated on a hand-labeled set of 31 questions across five fund fact sheets
(28 answerable from the corpus, 3 designed to have no answer in the documents).
Answers scored by an LLM judge (Claude Haiku) against human-verified ground truth.

| Metric | Value |
|---|---|
| RAG accuracy | 77.4% (24/31) |
| No-retrieval baseline accuracy | 16.1% (5/31) |
| Retrieval recall@4 | 85.7% (24/28) |

The no-retrieval baseline fails on nearly all document-specific questions (2026 NAVs,
returns, sector weights) because the data postdates the model's training. Retrieval
closes that gap.

**Failure analysis (7 RAG misses):**
- 5 misses trace to a ticker/name vocabulary mismatch: eval questions use the ticker
  "VFIAX" while that document mostly says "Vanguard 500 Index Fund," hurting retrieval
  for that fund. Planned fix: metadata-enriched chunks that embed the ticker into
  every chunk before indexing.
- 1 miss is a cross-document aggregation question ("which fund holds the most stocks?")
  that exceeds what top-4 retrieval covers across five documents.
- 1 is a documented LLM-judge false negative: the RAG answer matches ground truth
  exactly, but the judge scores it incorrect while restating the agreement. Kept in
  the reported number for honesty; per-question judgments are in outputs/evaluation.csv.

**Eval notes:** LLM-judged scores showed ±1 question run-to-run variance. Building the
judge surfaced several classic failure modes — markdown-fenced JSON breaking parsing,
missing question context, the judge "fact-checking" the reference with its own
knowledge, and malformed JSON output — each handled in src/05_evaluate.py.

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
   - Computes retrieval recall@4 over the answerable questions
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
- Chroma is used without LangChain so the retrieval logic is explicit and easy to inspect.
- The RAG prompt is intentionally strict: it must answer only from provided context or return `not found in documents`.

## Expected files

- `data/chunks.jsonl`
- `data/chroma/`
- `data/eval/questions.csv`
- `outputs/evaluation.csv`