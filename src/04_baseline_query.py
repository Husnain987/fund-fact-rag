from __future__ import annotations

import argparse
import os
from pathlib import Path

from anthropic import Anthropic
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
MODEL_NAME = "claude-haiku-4-5"

load_dotenv(ROOT / ".env")


def ask_baseline(question: str) -> str:
    api_key = os.getenv("ANTHROPIC_API_KEY")
    if not api_key:
        raise RuntimeError("ANTHROPIC_API_KEY is not set. Put it in the .env file.")

    prompt = f"""You are answering a question from general knowledge.

Question: {question}

Instructions:
- Answer from your own knowledge.
- If you are not confident, say exactly: not found in documents
- Keep the answer concise and factual.
"""

    client = Anthropic(api_key=api_key)
    response = client.messages.create(
        model=MODEL_NAME,
        max_tokens=300,
        temperature=0,
        messages=[{"role": "user", "content": prompt}],
    )

    return response.content[0].text


def main() -> None:
    parser = argparse.ArgumentParser(description="Ask a question using the no-retrieval baseline")
    parser.add_argument("question", nargs="?", default=None, help="Question to ask")
    args = parser.parse_args()

    if args.question:
        print(ask_baseline(args.question))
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
            print(ask_baseline(question))


if __name__ == "__main__":
    main()
