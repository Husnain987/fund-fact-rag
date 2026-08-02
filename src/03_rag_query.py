from __future__ import annotations

import argparse
import os
from pathlib import Path

import chromadb
from anthropic import Anthropic
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
CHROMA_DIR = Path(os.environ.get("RAG_CHROMA_DIR", str(ROOT / "data" / "chroma")))
COLLECTION_NAME = "fund_chunks"
MODEL_NAME = "claude-haiku-4-5"

load_dotenv(ROOT / ".env")


def get_client() -> chromadb.PersistentClient:
    return chromadb.PersistentClient(path=str(CHROMA_DIR))


def get_collection(client: chromadb.PersistentClient):
    return client.get_collection(name=COLLECTION_NAME)


def strip_identity_prefix(text: str, ticker: str | None, fund_name: str | None) -> str:
    """Remove the 'TICKER | Fund Name' identity line 01_chunk.py prepends for embedding.
    It must influence retrieval but never reach the generation prompt, so the two effects
    (findability vs. giving the model an explicit ticker mapping) stay attributable to retrieval."""
    if not ticker or not fund_name:
        return text
    prefix = f"{ticker} | {fund_name}\n"
    return text[len(prefix):] if text.startswith(prefix) else text


def build_prompt(question: str, retrieved_chunks: list[dict]) -> str:
    context_blocks = []
    for index, chunk in enumerate(retrieved_chunks, start=1):
        context_blocks.append(
            f"[Context {index}] doc_id={chunk['doc_id']} page={chunk['page_number']}\n{chunk['text']}"
        )

    context_text = "\n\n".join(context_blocks)
    return f"""You are answering a question using only the provided context.

Question: {question}

Context:
{context_text}

Instructions:
- Answer ONLY from the provided context.
- If the answer is not present in the context, say exactly: not found in documents
- Cite which doc_id you used in your response.
- Keep the answer concise and factual.
"""


def retrieve_chunks(question: str, top_k: int = 4) -> list[dict]:
    client = get_client()
    collection = get_collection(client)
    results = collection.query(query_texts=[question], n_results=top_k)

    retrieved = []
    for doc, metadata, distance in zip(
        results["documents"][0],
        results["metadatas"][0],
        results["distances"][0],
    ):
        retrieved.append(
            {
                "text": strip_identity_prefix(doc, metadata.get("ticker"), metadata.get("fund_name")),
                "doc_id": metadata["doc_id"],
                "page_number": metadata["page_number"],
                "chunk_index": metadata["chunk_index"],
                "distance": distance,
            }
        )
    return retrieved


def ask_rag(question: str, top_k: int = 4) -> str:
    api_key = os.getenv("ANTHROPIC_API_KEY")
    if not api_key:
        raise RuntimeError("ANTHROPIC_API_KEY is not set. Put it in the .env file.")

    retrieved_chunks = retrieve_chunks(question, top_k=top_k)
    prompt = build_prompt(question, retrieved_chunks)

    client = Anthropic(api_key=api_key)
    response = client.messages.create(
        model=MODEL_NAME,
        max_tokens=300,
        temperature=0,
        messages=[{"role": "user", "content": prompt}],
    )

    return response.content[0].text


def main() -> None:
    parser = argparse.ArgumentParser(description="Ask a question using the RAG pipeline")
    parser.add_argument("question", nargs="?", default=None, help="Question to ask")
    args = parser.parse_args()

    if args.question:
        print(ask_rag(args.question))
    else:
        print("Enter a question (press Ctrl+C to exit):")
        while True:
            try:
                question = input("Question> ").strip()
            except KeyboardInterrupt:
                print("\nGoodbye")
                break
            if not question:
                continue
            print(ask_rag(question))


if __name__ == "__main__":
    main()
