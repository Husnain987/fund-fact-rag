from __future__ import annotations

import argparse
import json
import os
import re
from pathlib import Path

import pdfplumber
from chromadb.utils.embedding_functions.onnx_mini_lm_l6_v2 import ONNXMiniLM_L6_V2

ROOT = Path(__file__).resolve().parents[1]
PDF_DIR = ROOT / "data" / "pdfs"
DEFAULT_OUTPUT_PATH = ROOT / "data" / "chunks.jsonl"

WORD_CHUNK_SIZE = 500  # whitespace-word budget for the "500word" chunk mode
WORD_CHUNK_OVERLAP = 50

CHUNK_SIZE_TOKENS = 250  # content-token budget for the "250token" chunk mode
OVERLAP_TOKENS = 25  # 10% of CHUNK_SIZE_TOKENS

# Manually curated for this 5-document corpus. At scale this would be sourced from
# a fund master data table, or parsed from each document's own header line, not
# hardcoded here.
DOC_ID_TO_FUND_NAME = {
    "fidelity_fxaix": "Fidelity 500 Index Fund",
    "ishares_ivv": "iShares Core S&P 500 ETF",
    "spdr_spy": "SPDR S&P 500 ETF Trust",
    "vanguard_vfiax": "Vanguard 500 Index Fund",
    "vanguard_vti": "Vanguard Total Stock Market ETF",
}


def load_tokenizer():
    """Load the same tokenizer/vocab the embedding function uses, from Chroma's own model cache."""
    from tokenizers import Tokenizer

    embedder = ONNXMiniLM_L6_V2()
    embedder._download_model_if_not_exists()
    tokenizer_path = os.path.join(
        embedder.DOWNLOAD_PATH, embedder.EXTRACTED_FOLDER_NAME, "tokenizer.json"
    )
    tokenizer = Tokenizer.from_file(tokenizer_path)
    # The embedding function's own tokenizer truncates/pads at 256; ours must not, or every
    # length measurement comes back clipped to 256 and looks fine when it isn't.
    tokenizer.no_truncation()
    tokenizer.no_padding()
    return tokenizer, embedder.max_tokens()


def tokenize_words(text: str) -> list[str]:
    return re.findall(r"\S+", text or "")


def word_token_counts(tokenizer, words: list[str]) -> list[int]:
    if not words:
        return []
    # BERT-style tokenizers split on whitespace before doing WordPiece, so per-word token
    # counts (special tokens excluded) sum to exactly the joint encoding of the words together.
    # Verified against this corpus before relying on it here.
    encodings = tokenizer.encode_batch(words, add_special_tokens=False)
    return [len(encoding.ids) for encoding in encodings]


def chunk_by_word_count(words: list[str], chunk_size: int, overlap: int) -> list[tuple[int, int]]:
    """Word-aligned chunk boundaries sized by raw whitespace-word count. Returns (start, end) index pairs."""
    n = len(words)
    if n == 0:
        return []

    ranges: list[tuple[int, int]] = []
    start = 0
    while start < n:
        end = min(n, start + chunk_size)
        ranges.append((start, end))
        if end >= n:
            break
        start += chunk_size - overlap
    return ranges


def chunk_by_tokens(
    words: list[str],
    token_counts: list[int],
    chunk_size_tokens: int,
    overlap_tokens: int,
) -> list[tuple[int, int]]:
    """Word-aligned chunk boundaries sized by real token budget. Returns (start, end) index pairs."""
    n = len(words)
    if n == 0:
        return []

    ranges: list[tuple[int, int]] = []
    start = 0
    while start < n:
        total = 0
        end = start
        while end < n:
            next_total = total + token_counts[end]
            if next_total > chunk_size_tokens and end > start:
                break
            total = next_total
            end += 1
        ranges.append((start, end))

        if end >= n:
            break

        back = end
        overlap_total = 0
        while back > start and overlap_total < overlap_tokens:
            back -= 1
            overlap_total += token_counts[back]

        start = back if back > start else start + 1

    return ranges


def build_chunks_for_pdf(pdf_path: Path, tokenizer, chunk_mode: str, enrich_ticker: bool) -> list[dict]:
    doc_id = pdf_path.stem
    words: list[str] = []
    word_page_numbers: list[int] = []

    with pdfplumber.open(pdf_path) as pdf:
        for page_number, page in enumerate(pdf.pages, start=1):
            page_text = page.extract_text() or ""
            page_words = tokenize_words(page_text)
            if page_words:
                words.extend(page_words)
                word_page_numbers.extend([page_number] * len(page_words))

    ticker = fund_name = prefix = None
    if enrich_ticker:
        ticker = doc_id.rsplit("_", 1)[-1].upper()
        fund_name = DOC_ID_TO_FUND_NAME[doc_id]
        prefix = f"{ticker} | {fund_name}\n"

    if chunk_mode == "500word":
        ranges = chunk_by_word_count(words, WORD_CHUNK_SIZE, WORD_CHUNK_OVERLAP)
    else:
        content_budget = CHUNK_SIZE_TOKENS
        if enrich_ticker:
            # Prefix tokens come out of the content budget, not on top of it.
            prefix_tokens = len(tokenizer.encode(prefix, add_special_tokens=False).ids)
            content_budget = CHUNK_SIZE_TOKENS - prefix_tokens
        token_counts = word_token_counts(tokenizer, words)
        ranges = chunk_by_tokens(words, token_counts, content_budget, OVERLAP_TOKENS)

    chunks: list[dict] = []
    for chunk_index, (start, end) in enumerate(ranges):
        content = " ".join(words[start:end])
        chunk = {
            "doc_id": doc_id,
            "page_number": word_page_numbers[start],
            "chunk_index": chunk_index,
            "start_word_index": start,
            "text": f"{prefix}{content}" if enrich_ticker else content,
        }
        if enrich_ticker:
            chunk["ticker"] = ticker
            chunk["fund_name"] = fund_name
        chunks.append(chunk)

    return chunks


def verify_chunks(tokenizer, max_tokens: int, chunks: list[dict], enforce: bool) -> None:
    """Re-encode every written chunk exactly as the embedding function will. When `enforce` is
    set, assert none exceeds the model's hard truncation limit instead of assuming the budget
    held. When not set (the 500-word mode, which is deliberately expected to truncate), just
    report the max observed length."""
    worst = 0
    over_limit = 0
    for chunk in chunks:
        n_tokens = len(tokenizer.encode(chunk["text"]).ids)  # default add_special_tokens=True
        worst = max(worst, n_tokens)
        if n_tokens > max_tokens:
            over_limit += 1
            if enforce:
                raise AssertionError(
                    f"Chunk {chunk['doc_id']}::{chunk['chunk_index']} encodes to {n_tokens} tokens "
                    f"(incl. [CLS]/[SEP]), exceeding the model's {max_tokens}-token limit."
                )
    print(
        f"Verified {len(chunks)} chunks: max encoded length {worst} tokens (limit {max_tokens}); "
        f"{over_limit} chunk(s) exceed the limit."
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Chunk fund fact sheet PDFs")
    parser.add_argument("--chunk-mode", choices=["500word", "250token"], default="250token")
    parser.add_argument(
        "--ticker",
        action="store_true",
        help="Prepend a 'TICKER | Fund Name' identity line to each chunk's text (embedded, stripped before generation)",
    )
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_PATH)
    args = parser.parse_args()

    pdf_files = sorted(PDF_DIR.glob("*.pdf"))
    if not pdf_files:
        raise FileNotFoundError(f"No PDF files found in {PDF_DIR}")

    tokenizer, max_tokens = load_tokenizer()

    all_chunks: list[dict] = []
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as output_file:
        for pdf_path in pdf_files:
            chunks = build_chunks_for_pdf(pdf_path, tokenizer, args.chunk_mode, args.ticker)
            for chunk in chunks:
                output_file.write(json.dumps(chunk, ensure_ascii=False) + "\n")
            all_chunks.extend(chunks)
            print(f"{pdf_path.stem}: {len(chunks)} chunks")

    print(f"Wrote chunks to {args.output}")
    verify_chunks(tokenizer, max_tokens, all_chunks, enforce=(args.chunk_mode == "250token"))


if __name__ == "__main__":
    main()
