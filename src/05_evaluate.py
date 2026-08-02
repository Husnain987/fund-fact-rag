from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
EVAL_CSV = ROOT / "data" / "eval" / "questions.csv"
DEFAULT_OUTPUT_CSV = ROOT / "outputs" / "evaluation.csv"
DEFAULT_K = 4

load_dotenv(ROOT / ".env")


def load_module_from_path(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    module = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(module)
    return module


def judge_with_anthropic(api_client, question: str, ground_truth: str, answer: str) -> dict:
    prompt = f"""You are a strict judge. Treat the ground truth as authoritative and correct. Do NOT use your own knowledge to verify or dispute the ground truth. Your only job is to decide whether the model answer AGREES with the ground truth for the question asked. Minor wording or formatting differences are fine; the substance must match.

Question:
{question}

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
        max_tokens=400,
        temperature=0,
        messages=[{"role": "user", "content": prompt}],
    )

    # Response parsing: expect the assistant to output the JSON as text
    text = resp.content[0].text
    # Extract the JSON object even if the model wraps it in markdown fences
    import json
    import re

    match = re.search(r"\{.*\}", text, re.DOTALL)
    cleaned = match.group(0) if match else text.strip()
    try:
        parsed = json.loads(cleaned)
    except Exception:
        # Truncated or malformed JSON: salvage the verdict field if present
        verdict = re.search(r'"correct"\s*:\s*(true|false)', text, re.IGNORECASE)
        if verdict:
            parsed = {"correct": verdict.group(1).lower() == "true", "reason": text.strip()[:200]}
        else:
            parsed = {"correct": False, "reason": text.strip()[:200]}
    return parsed


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate the RAG pipeline against ground-truth questions")
    parser.add_argument("--k", type=int, default=DEFAULT_K, help=f"Number of chunks to retrieve (default: {DEFAULT_K})")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_CSV, help="Path to write detailed results CSV")
    args = parser.parse_args()
    k = args.k
    output_csv = args.output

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
    recall_total = 0

    for _, row in df.iterrows():
        question = str(row["question"])
        ground_truth = str(row["ground_truth_answer"])
        source_doc = str(row["source_doc_id"]) if not pd.isna(row["source_doc_id"]) else ""

        # Retrieve top-k chunks and compute recall@k
        # (skip rows with no source doc - "not in corpus" questions have nothing to retrieve)
        retrieved = rag_mod.retrieve_chunks(question, top_k=k)
        recall_eligible = source_doc.strip().lower() not in ("", "none")
        recall = recall_eligible and any(str(item.get("doc_id")) == source_doc for item in retrieved)

        # Get RAG answer
        rag_answer = rag_mod.ask_rag(question, top_k=k)

        # Get baseline answer
        baseline_answer = baseline_mod.ask_baseline(question)

        # Judge RAG and baseline answers against ground truth
        rag_judgment = judge_with_anthropic(anthropic_client, question, ground_truth, rag_answer)
        baseline_judgment = judge_with_anthropic(anthropic_client, question, ground_truth, baseline_answer)

        rag_is_correct = bool(rag_judgment.get("correct") is True)
        baseline_is_correct = bool(baseline_judgment.get("correct") is True)

        rag_correct += int(rag_is_correct)
        baseline_correct += int(baseline_is_correct)
        recall_hits += int(recall)
        recall_total += int(recall_eligible)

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
                f"recall_at_{k}": recall,
            }
        )

    out_df = pd.DataFrame(results)
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(output_csv, index=False)

    n = len(df)
    rag_acc = rag_correct / n if n else 0
    baseline_acc = baseline_correct / n if n else 0
    recall_at_k = recall_hits / recall_total if recall_total else 0

    print(f"Wrote detailed results to {output_csv}")
    print("Summary:")
    print(f"- k (chunks retrieved): {k}")
    print(f"- Questions evaluated: {n}")
    print(f"- RAG accuracy: {rag_acc:.2%} ({rag_correct}/{n})")
    print(f"- Baseline accuracy: {baseline_acc:.2%} ({baseline_correct}/{n})")
    print(f"- Retrieval recall@{k}: {recall_at_k:.2%} ({recall_hits}/{recall_total})")


if __name__ == "__main__":
    main()