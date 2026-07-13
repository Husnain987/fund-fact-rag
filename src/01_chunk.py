from __future__ import annotations

import json
import re
from pathlib import Path

import pdfplumber

ROOT = Path(__file__).resolve().parents[1]
PDF_DIR = ROOT / "data" / "pdfs"
OUTPUT_PATH = ROOT / "data" / "chunks.jsonl"
CHUNK_SIZE = 500
OVERLAP = 50


def tokenize(text: str) -> list[str]:
    return re.findall(r"\S+", text or "")


def chunk_text(tokens: list[str], chunk_size: int, overlap: int) -> list[list[str]]:
    if not tokens:
        return []

    chunks: list[list[str]] = []
    start = 0
    while start < len(tokens):
        end = min(len(tokens), start + chunk_size)
        chunk_tokens = tokens[start:end]
        if not chunk_tokens:
            break
        chunks.append(chunk_tokens)
        if end == len(tokens):
            break
        start += chunk_size - overlap
        if start < 0:
            start = 0
    return chunks


def build_chunks_for_pdf(pdf_path: Path) -> list[dict]:
    doc_id = pdf_path.stem
    all_tokens: list[str] = []
    token_page_numbers: list[int] = []

    with pdfplumber.open(pdf_path) as pdf:
        for page_number, page in enumerate(pdf.pages, start=1):
            page_text = page.extract_text() or ""
            page_tokens = tokenize(page_text)
            if page_tokens:
                all_tokens.extend(page_tokens)
                token_page_numbers.extend([page_number] * len(page_tokens))

    text_chunks: list[dict] = []
    for chunk_index, chunk_tokens in enumerate(chunk_text(all_tokens, CHUNK_SIZE, OVERLAP)):
        start_token_index = 0
        if chunk_index > 0:
            start_token_index = max(0, chunk_index * (CHUNK_SIZE - OVERLAP))

        start_page = token_page_numbers[start_token_index] if start_token_index < len(token_page_numbers) else 1
        text = " ".join(chunk_tokens)
        text_chunks.append(
            {
                "doc_id": doc_id,
                "page_number": start_page,
                "chunk_index": chunk_index,
                "text": text,
            }
        )

    return text_chunks


def main() -> None:
    pdf_files = sorted(PDF_DIR.glob("*.pdf"))
    if not pdf_files:
        raise FileNotFoundError(f"No PDF files found in {PDF_DIR}")

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT_PATH.open("w", encoding="utf-8") as output_file:
        for pdf_path in pdf_files:
            chunks = build_chunks_for_pdf(pdf_path)
            for chunk in chunks:
                output_file.write(json.dumps(chunk, ensure_ascii=False) + "\n")
            print(f"{pdf_path.stem}: {len(chunks)} chunks")

    print(f"Wrote chunks to {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
