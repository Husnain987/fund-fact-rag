from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
EVAL_CSV = ROOT / "data" / "eval" / "questions.csv"
OUTPUT_CSV = ROOT / "outputs" / "evaluation.csv"

load_dotenv(ROOT / ".env")


def load_module_from_path(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    module = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(module)
    return module


def judge_with_anthropic(api_client, ground_truth: str, answer: str) -> dict:
    prompt = f"""You are a strict judge. Decide whether the model answer is CORRECT with respect to the ground-truth reference.

Ground truth:
{ground_truth}

Model answer:
{answer}

Respond with a JSON object exactly with these keys:
- correct: true or false
- reason: one-sentence justification for the judgment (concise)

Do not output any extra text.
"""

    resp = api_client.messages.create(
        model="claude-haiku-4-5",
        max_tokens=200,
        temperature=0,
        messages=[{"role": "user", "content": prompt}],
    )

    # Response parsing: expect the assistant to output the JSON as text
    text = resp.content[0].text
    # Try a safe parse by extracting a JSON-looking substring
    import json

    try:
        parsed = json.loads(text.strip())
    except Exception:
        # Fallback: wrap heuristic parsing
        parsed = {"correct": False, "reason": text.strip()[:200]}
    return parsed


def main() -> None:
    if not EVAL_CSV.exists():
        print(f"Evaluation file not found: {EVAL_CSV}")
        print("Create data/eval/questions.csv with columns: question,ground_truth_answer,source_doc_id")
        sys.exit(1)

    df = pd.read_csv(EVAL_CSV)
    required = {"question", "ground_truth_answer", "source_doc_id"}
    if not required.issubset(set(df.columns)):
        print(f"questions.csv must contain columns: {required}")
        sys.exit(1)

    # Load helper modules
    rag_mod = load_module_from_path("rag_mod", ROOT / "src" / "03_rag_query.py")
    baseline_mod = load_module_from_path("baseline_mod", ROOT / "src" / "04_baseline_query.py")

    # Import Anthropic here lazily so we only require an API key if running full evaluation
    from anthropic import Anthropic
    import os

    api_key = os.getenv("ANTHROPIC_API_KEY")
    if not api_key:
        print("ANTHROPIC_API_KEY not set in .env; set it to run full evaluation.")
        print("This script will still validate inputs and show how many questions to evaluate.")
        print(f"Found {len(df)} questions. Populate .env and re-run to perform evaluation.")
        sys.exit(0)

    anthropic_client = Anthropic(api_key=api_key)

    results = []
    rag_correct = 0
    baseline_correct = 0
    recall_hits = 0

    for _, row in df.iterrows():
        question = str(row["question"])
        ground_truth = str(row["ground_truth_answer"])
        source_doc = str(row["source_doc_id"]) if not pd.isna(row["source_doc_id"]) else ""

        # Retrieve top-4 chunks and compute recall@4
        retrieved = rag_mod.retrieve_chunks(question, top_k=4)
        recall = any(str(item.get("doc_id")) == source_doc for item in retrieved)

        # Get RAG answer
        rag_answer = rag_mod.ask_rag(question, top_k=4)

        # Get baseline answer
        baseline_answer = baseline_mod.ask_baseline(question)

        # Judge RAG
        rag_judgment = judge_with_anthropic(anthropic_client, ground_truth, rag_answer)
        baseline_judgment = judge_with_anthropic(anthropic_client, ground_truth, baseline_answer)

        rag_is_correct = bool(rag_judgment.get("correct") is True)
        baseline_is_correct = bool(baseline_judgment.get("correct") is True)

        rag_correct += int(rag_is_correct)
        baseline_correct += int(baseline_is_correct)
        recall_hits += int(recall)

        results.append(
            {
                "question": question,
                "ground_truth_answer": ground_truth,
                "source_doc_id": source_doc,
                "rag_answer": rag_answer,
                "baseline_answer": baseline_answer,
                "rag_correct": rag_is_correct,
                "rag_reason": rag_judgment.get("reason", ""),
                "baseline_correct": baseline_is_correct,
                "baseline_reason": baseline_judgment.get("reason", ""),
                "recall_at_4": recall,
            }
        )

    out_df = pd.DataFrame(results)
    OUTPUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(OUTPUT_CSV, index=False)

    n = len(df)
    rag_acc = rag_correct / n if n else 0
    baseline_acc = baseline_correct / n if n else 0
    recall_at_4 = recall_hits / n if n else 0

    print(f"Wrote detailed results to {OUTPUT_CSV}")
    print("Summary:")
    print(f"- Questions evaluated: {n}")
    print(f"- RAG accuracy: {rag_acc:.2%} ({rag_correct}/{n})")
    print(f"- Baseline accuracy: {baseline_acc:.2%} ({baseline_correct}/{n})")
    print(f"- Retrieval recall@4: {recall_at_4:.2%} ({recall_hits}/{n})")


if __name__ == "__main__":
    main()
