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

31 hand-labeled questions across five fund fact sheets from five different issuers
(28 answerable from the corpus, 3 written to have no answer in the documents).
Answers scored by an LLM judge (Claude Haiku) against human-verified ground truth.

| Configuration | Accuracy | Document-level recall@4 |
|---|---|---|
| No retrieval (baseline) | 16.1% (5/31) | n/a |
| RAG | 77.4% (24/31) | 85.7% (24/28) |
| RAG + ticker enrichment | 96.8% (30/31) | 96.4% (27/28) |

The no-retrieval baseline fails on nearly all document-specific questions (2026 NAVs,
returns, sector weights) because the data postdates the model's training.

**Read the recall column precisely.** It checks whether any chunk from the correct
source document appeared in the top four. It does not check whether the chunk
containing the answer appeared. That distinction turned out to matter, and it is
discussed below.

## Retrieval experiments

Two changes were tested as a 2x2, all four cells run fresh under identical conditions
(same embedding function, distance metric, generation prompt, judge, question set, k=4).

**Ticker enrichment:** an identity line (`VFIAX | Vanguard 500 Index Fund`) prepended to
every chunk's text before indexing. The line is stripped from retrieved chunks before
the generation prompt is built, so any gain is attributable to retrieval rather than to
handing the model a ticker-to-name mapping.

**Chunk sizing:** 500 whitespace words (the original, which exceeds the embedding
model's input limit) versus 250 real WordPiece tokens (which fits).

| Chunk config | Ticker | Chunks | Accuracy | Doc-level recall@4 |
|---|---|---|---|---|
| 500-word | off | 18 | 77.4% (24/31) | 85.7% (24/28) |
| 500-word | on | 18 | 96.8% (30/31) | 96.4% (27/28) |
| 250-token | off | 50 | 61.3% (19/31) | 78.6% (22/28) |
| 250-token | on | 52 | 77.4% (24/31) | 96.4% (27/28) |

**Ticker enrichment works, and the mechanism is confirmed.** Six questions moved
wrong to right in the 500-word config with zero regressions, against a documented
run-to-run judge variance of plus or minus one question. Five of the seven flips in the
250-token config were exactly the ticker-mismatch questions predicted going in. On
"What is VFIAX's expense ratio?", the unenriched 250-token index returned zero chunks
from the Vanguard document in the top four; the enriched index returned three of four.

**Shrinking chunks to fit the token limit made things worse.** See the limitation
section below for why.

### Caveats on the ticker result

The eval questions mostly reference funds by ticker, and this fix puts tickers in every
chunk. The failure mode that was fixed is the one this eval set measures. A user asking
"what does the Vanguard S&P 500 fund charge" benefits less, and one asking "which of
these is cheapest" benefits not at all. How much of the 19-point gain survives
differently phrased queries has not been measured.

The fund name mapping is a hand-written dict of five entries in `01_chunk.py`. At scale
it would come from a fund master table or a parsed document header.

## Known limitation: chunks exceed the embedding model's input limit

`01_chunk.py` originally split on whitespace, so `CHUNK_SIZE = 500` meant 500
whitespace-delimited words, not 500 model tokens. Chroma's default embedding function
truncates input at 256 WordPiece tokens
(`tokenizer.enable_truncation(max_length=256)` in
`chromadb/utils/embedding_functions/onnx_mini_lm_l6_v2.py`), silently, with no warning
and no exception.

Measured against the actual tokenizer on the real corpus:

| Measurement | 500-word config |
|---|---|
| Chunks in index | 18 |
| Words per chunk (min / median / max) | 82 / 500 / 500 |
| True model tokens per chunk (min / median / max) | 133 / 679 / 1115 |
| Tokens per word (median) | 1.36 |
| Chunks exceeding the 256-token limit | 17 of 18 (94%) |
| Words actually embedded per chunk (min / median / max) | 82 / 172 / 210 |
| Share of document text represented in any vector | 42% |

Text past roughly the first 172 words of a chunk is stored in Chroma and passed to the
generation model once retrieved, but contributes nothing to the vector that decides
whether the chunk gets retrieved. The chunk stride is 450 words, so about 278 words of
every 450 fall outside any embedded prefix. The 50-word overlap was far too small to
cover that gap.

### Why the obvious fix made things worse

Re-sizing chunks to a 250-token budget (25-token overlap, word-aligned, every written
chunk re-encoded and asserted under 256, max observed 252) eliminated the truncation
and dropped accuracy from 77.4% to 61.3%.

Inspecting the questions that flipped showed a consistent cause. The 500-word chunks
were large enough that one chunk typically held a full page of the fact sheet, so NAV,
expense ratio, and returns all travelled together and any hit on the right document
delivered everything the model needed. The 250-token chunks split those facts apart.
Retrieval then had to find the specific fragment, not just the right document, and the
recall metric could not see the difference because it only checks document identity.

Raising k did not recover it. At k=12 the context volume is comparable to the original
(about 3000 tokens versus 2716), document-level recall ties the baseline, and accuracy
is still well below it. The problem is fact fragmentation, not context volume and not
document retrieval.

### The honest state of this

The highest-scoring configuration, 500-word plus ticker, is also the one that still
truncates. That is not a coincidence and it is worth being explicit about: the identity
line sits at the front of the chunk, so it always lands inside the 256-token window.
Retrieval succeeds off the prefix, and the oversized chunk then hands the generation
model an entire page. The truncated tail was never load-bearing for retrieval in this
eval, which is why document-level recall lands at exactly 96.4% in both chunk configs.
Chunk size stopped mattering for retrieval once the prefix was there.

So the top cell is not really doing chunk retrieval. It is doing document routing.

The right resolution is an embedding model with a longer input window, which would
allow page-sized chunks with nothing truncated and nothing fragmented. That is a
separate change requiring its own evaluation and is not claimed here.

## What breaks at scale

With five documents, a ticker prefix effectively selects the document and a 500-word
chunk delivers a whole page. At five thousand fact sheets, the prefix still routes to
the right fund, but that fund has hundreds of chunks and the prefix does nothing to
discriminate between them. Within-document retrieval becomes the binding constraint and
the fragmentation problem documented above becomes the dominant failure mode.

The 96.8% number should be read as a result on a five-document corpus with
ticker-phrased questions, not as a general accuracy figure.

## Failure analysis (7 misses, pre-enrichment)

**5 of 7: ticker and fund-name vocabulary mismatch.** Questions ask about "VFIAX" while
the source document says "Vanguard 500 Index Fund." The string "VFIAX" appeared in
exactly 1 of the 18 indexed chunks. Dense embeddings are weak on rare lexical keys, so a
question anchored on a ticker had almost nothing to match. Verified that this was **not**
a truncation artifact: in the one chunk containing it, VFIAX sits at word 37, well inside
that chunk's 161-word embedded prefix. The two problems are independent. Addressed by
ticker enrichment above.

**1 of 7: cross-document aggregation.** "Which fund holds the most stocks?" requires
evidence from all five documents, and top-4-overall can reach at most four. A structural
ceiling of fixed global top-k, not a ranking error. The fix is top-k per document for
comparison-style questions, which is not implemented. Notably, comparison questions were
also where ticker enrichment occasionally hurt, since a ticker anchor can pull retrieval
toward one fund at the expense of the comparison set.

**1 of 7: LLM-judge false negative.** The RAG answer matched ground truth, but the judge
scored it incorrect while restating in its own explanation that the two agreed. Kept in
the reported number. Editing your own eval results by hand means you no longer have an
eval. Per-question judgments are in `outputs/evaluation.csv`.

**Eval notes:** LLM-judged scores show plus or minus one question of run-to-run variance,
which is 3.2% on 31 questions. Any reported difference smaller than that should not be
treated as real. Resolving finer differences would require a larger question set rather
than further tuning. Building the judge surfaced several classic failure modes:
markdown-fenced JSON breaking the parser, missing question context, the judge
fact-checking the reference against its own knowledge, and malformed JSON output. Each is
handled in `src/05_evaluate.py`.

## Architecture

1. `src/01_chunk.py`
   - Extracts text from each PDF in `data/pdfs/`
   - Chunks the text. Fixed-size rather than heading-aware on purpose: five issuers
     means five layouts, and a heading parser tuned to one would break on the others.
   - Optionally prepends the `TICKER | Fund Name` identity line
   - Attaches `doc_id`, `page_number`, `chunk_index`, `ticker`, `fund_name` metadata
   - Writes to `data/chunks.jsonl`

2. `src/02_embed_index.py`
   - Embeds chunk text with Chroma's default embedding function (all-MiniLM-L6-v2)
   - Stores vectors in a persistent Chroma collection under `data/chroma/`
   - Distance metric is Chroma's default, squared L2. Embeddings from this model are
     unit length, so squared L2 equals 2 minus twice the cosine similarity, which is
     monotonic in cosine. Top-4 ordering is identical either way.

3. `src/03_rag_query.py`
   - Embeds the question with the same model, retrieves top k chunks
   - Strips the identity line from retrieved text before building the prompt
   - Builds a context-only prompt containing just those chunks and the question
   - Returns an answer with citations to the source `doc_id`

4. `src/04_baseline_query.py`
   - Same question to Claude with no retrieved context

5. `src/05_evaluate.py`
   - Runs both pipelines on every question, judges correctness against ground truth,
     computes document-level recall@k, writes per-question results to
     `outputs/evaluation.csv`

6. `app.py`
   - Streamlit UI showing the answer, the retrieved chunks, and a baseline comparison

Per-cell artifacts from the 2x2 are under `experiments/`.

## Retrieval design

Single-stage dense vector similarity, top 4. No reranker, no hybrid retrieval, no query
rewriting.

`k = 4` because it was measured. Single-stage because it keeps failures attributable:
add a reranker and a miss has three possible causes instead of one. A reranker would not
have helped the original failures anyway, since the misses were chunks that never
entered the candidate set, not chunks that entered and were ordered badly.

The unimplemented change most likely to matter next is sparse keyword retrieval (BM25)
alongside the dense search, which targets the same rare-lexical-key weakness that ticker
enrichment addresses, but without needing a curated name mapping.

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

- `.env`, the source PDFs, the generated Chroma store, and `data/chunks.jsonl` are gitignored.
- Chroma's local embedding function avoids needing a second API key for embeddings.
- Chroma is used without LangChain so the retrieval logic stays inspectable.
- The RAG prompt is deliberately strict: answer only from the provided context, or return `not found in documents`.
