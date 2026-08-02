# fund-fact-rag

Retrieval-augmented QA over mutual fund and ETF fact sheet PDFs, benchmarked against a no-retrieval baseline and scored on a hand-labeled question set.

## Project overview

A step-by-step RAG pipeline built without LangChain or LlamaIndex, so every component is explicit and independently debuggable:

- `pdfplumber` for PDF text extraction
- Chroma for vector storage and similarity search, using its default local embedding function (all-MiniLM-L6-v2, 384 dimensions, run through ONNX)
- `anthropic` for Claude Haiku 4.5 as the generation model
- `Streamlit` for an interactive UI

The model never sees the full documents. It only sees the chunks retrieval selected.

## Results

Evaluated on 31 hand-labeled questions across five fund fact sheets from five different
issuers (28 answerable from the corpus, 3 written to have no answer in the documents).
Answers scored by an LLM judge (Claude Haiku) against human-verified ground truth.

| Metric | Value |
|---|---|
| No-retrieval baseline accuracy | 16.1% (5/31) |
| RAG accuracy | 77.4% (24/31) |
| Retrieval recall@4 | 85.7% (24/28) |

The no-retrieval baseline fails on nearly all document-specific questions (2026 NAVs,
returns, sector weights) because the data postdates the model's training. Retrieval
closes that gap.

## Known limitation: chunks exceed the embedding model's input limit

Found while auditing the repo after the evaluation above. Documenting it here rather
than quietly fixing it, because it changes how the recall number should be read.

`01_chunk.py` splits on whitespace, so `CHUNK_SIZE = 500` means 500 whitespace-delimited
words, not 500 model tokens. Chroma's default embedding function truncates input at 256
WordPiece tokens (`tokenizer.enable_truncation(max_length=256)` in
`chromadb/utils/embedding_functions/onnx_mini_lm_l6_v2.py`). It does this silently, with
no warning and no exception.

Measured against the actual tokenizer on the real corpus:

| Measurement | Value |
|---|---|
| Chunks in index | 18 |
| Words per chunk (min / median / max) | 82 / 500 / 500 |
| True model tokens per chunk (min / median / max) | 133 / 679 / 1115 |
| Tokens per word (median) | 1.36 |
| Chunks exceeding the 256-token limit | 17 of 18 (94%) |
| Words actually embedded per chunk (min / median / max) | 82 / 172 / 210 |
| Share of document text represented in any vector | 42% |

Consequence: text past roughly the first 172 words of a chunk is stored in Chroma and
passed to the generation model once that chunk is retrieved, but contributes nothing to
the vector that decides whether the chunk gets retrieved at all. The chunk stride is 450
words (500 minus 50 overlap), so about 278 words of every 450 fall outside any embedded
prefix. The 50-word overlap was too small to cover that gap and was not doing the job it
was added for.

This means **86% recall@4 was achieved while searching less than half the corpus.**

Planned fix, not yet implemented:

1. Count chunk length with the model's own tokenizer instead of whitespace, and size
   chunks to the real 256-token limit.
2. Accept the tradeoff that comes with it. Smaller chunks means more of them, so top-4
   covers less source text than it does now and `k` likely has to increase.
3. Re-run the same 31 questions and report recall@4 and accuracy before and after.

No improvement is claimed until step 3 is done.

## Failure analysis (7 RAG misses)

**5 of 7: ticker and fund-name vocabulary mismatch.** Eval questions ask about "VFIAX"
while the source document refers to the "Vanguard 500 Index Fund." The string "VFIAX"
appears in exactly 1 of the 18 indexed chunks. Dense embeddings are weak on rare lexical
keys like tickers, so a question anchored on the ticker has almost nothing to match
against. Verified separately that this is **not** a truncation artifact: in the one chunk
that contains it, VFIAX sits at word 37, well inside that chunk's 161-word embedded
prefix. The two problems are independent. Planned fix: stamp the ticker and full fund
name into every chunk body before indexing, and evaluate adding sparse keyword retrieval
alongside the dense search.

**1 of 7: cross-document aggregation.** "Which fund holds the most stocks?" requires
evidence from all five documents, and top-4-overall can reach at most four. This is a
structural ceiling of fixed global top-k, not a ranking error. Planned fix: retrieve
top-k per document for comparison-style questions.

**1 of 7: LLM-judge false negative.** The RAG answer matches ground truth, but the judge
scored it incorrect while restating in its own explanation that the two agree. Kept in
the reported number. Editing your own eval results by hand means you no longer have an
eval. Per-question judgments are in `outputs/evaluation.csv`.

**Eval notes:** LLM-judged scores showed plus or minus one question of run-to-run
variance. Building the judge surfaced several classic failure modes: markdown-fenced JSON
breaking the parser, missing question context, the judge fact-checking the reference
against its own knowledge, and malformed JSON output. Each is handled in
`src/05_evaluate.py`.

## Architecture

1. `src/01_chunk.py`
   - Extracts text from each PDF in `data/pdfs/`
   - Splits into fixed 500-word chunks with 50-word overlap. Fixed rather than
     heading-aware on purpose: five issuers means five different layouts, and a
     heading parser tuned to one of them would break on the others.
   - Attaches `doc_id`, `page_number`, and `chunk_index` metadata
   - Writes to `data/chunks.jsonl`

2. `src/02_embed_index.py`
   - Loads `data/chunks.jsonl`
   - Embeds chunk text with Chroma's default embedding function (all-MiniLM-L6-v2)
   - Stores vectors in a persistent Chroma collection under `data/chroma/`
   - Distance metric is Chroma's default, squared L2. Embeddings from this model are
     unit length, so squared L2 equals 2 minus twice the cosine similarity. That is
     monotonic in cosine, so the top-4 ordering is identical either way.

3. `src/03_rag_query.py`
   - Embeds the question with the same model, retrieves top 4 chunks from Chroma
   - Builds a context-only prompt containing just those 4 chunks and the question
   - Returns an answer with citations to the source `doc_id`

4. `src/04_baseline_query.py`
   - Sends the same question to Claude with no retrieved context
   - Provides the no-retrieval baseline for comparison

5. `src/05_evaluate.py`
   - Loads `data/eval/questions.csv`
   - Runs both pipelines on every question
   - Uses Claude to judge correctness against human-labeled ground truth
   - Computes recall@4 over the answerable questions
   - Writes per-question results to `outputs/evaluation.csv`

6. `app.py`
   - Streamlit UI showing the answer, the retrieved chunks, and an optional
     baseline comparison

## Retrieval design

Single-stage dense vector similarity, top 4. No reranker, no hybrid retrieval, no query
rewriting.

`k = 4` because it was measured: recall@4 is 86%. Single-stage because it keeps failures
attributable. Add a reranker and a miss has three possible causes instead of one. A
reranker would not have helped these failures anyway, since the misses were chunks that
never entered the candidate set, not chunks that entered and were ordered badly.

## Setup

```bash
python -m venv .venv
. .venv/bin/activate          # Windows: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
cp .env.example .env          # then add ANTHROPIC_API_KEY
```

Place PDF fact sheets in `data/pdfs/`.

## Running the pipeline

```bash
python src/01_chunk.py
python src/02_embed_index.py
python src/03_rag_query.py "What is the expense ratio of the fund?"
python src/04_baseline_query.py "What is the expense ratio of the fund?"
python src/05_evaluate.py
streamlit run app.py
```

`data/eval/questions.csv` needs the columns `question`, `ground_truth_answer`,
and `source_doc_id`.

## Notes

- `.env`, the source PDFs, the generated Chroma store, and `data/chunks.jsonl` are all gitignored.
- Chroma's local embedding function avoids needing a second API key for embeddings.
- Chroma is used without LangChain so the retrieval logic stays inspectable.
- The RAG prompt is deliberately strict: answer only from the provided context, or return `not found in documents`.

## Expected files

- `data/chunks.jsonl`
- `data/chroma/`
- `data/eval/questions.csv`
- `outputs/evaluation.csv`