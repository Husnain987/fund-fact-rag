from __future__ import annotations

import argparse
import json
from pathlib import Path

import chromadb
from chromadb.utils import embedding_functions

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CHUNKS_PATH = ROOT / "data" / "chunks.jsonl"
DEFAULT_CHROMA_DIR = ROOT / "data" / "chroma"
COLLECTION_NAME = "fund_chunks"


def load_chunks(path: Path) -> list[dict]:
    if not path.exists():
        raise FileNotFoundError(f"Chunk file not found: {path}")

    rows: list[dict] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Embed and index chunks into Chroma")
    parser.add_argument("--chunks", type=Path, default=DEFAULT_CHUNKS_PATH)
    parser.add_argument("--chroma-dir", type=Path, default=DEFAULT_CHROMA_DIR)
    args = parser.parse_args()

    chunks = load_chunks(args.chunks)
    if not chunks:
        raise ValueError("No chunks found to index")

    args.chroma_dir.mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(path=str(args.chroma_dir))

    if COLLECTION_NAME in {collection.name for collection in client.list_collections()}:
        client.delete_collection(COLLECTION_NAME)

    embedding_function = embedding_functions.DefaultEmbeddingFunction()
    collection = client.create_collection(name=COLLECTION_NAME, embedding_function=embedding_function)

    documents = [chunk["text"] for chunk in chunks]
    metadatas = []
    for chunk in chunks:
        metadata = {
            "doc_id": chunk["doc_id"],
            "page_number": chunk["page_number"],
            "chunk_index": chunk["chunk_index"],
        }
        if "ticker" in chunk:
            metadata["ticker"] = chunk["ticker"]
        if "fund_name" in chunk:
            metadata["fund_name"] = chunk["fund_name"]
        metadatas.append(metadata)
    ids = [f"{chunk['doc_id']}::{chunk['chunk_index']}" for chunk in chunks]

    collection.add(documents=documents, metadatas=metadatas, ids=ids)

    print(f"Indexed {len(chunks)} chunks into collection '{COLLECTION_NAME}'")
    print(f"Collection size: {collection.count()}")


if __name__ == "__main__":
    main()
