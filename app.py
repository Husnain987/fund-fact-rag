from __future__ import annotations

from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

load_dotenv(Path(".env"))

ROOT = Path(__file__).resolve().parent


def load_module(name: str, path: Path):
    spec = spec_from_file_location(name, str(path))
    module = module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(module)
    return module

rag_mod = load_module("rag_query", ROOT / "src" / "03_rag_query.py")
baseline_mod = load_module("baseline_query", ROOT / "src" / "04_baseline_query.py")


def render_retrieved_chunks(chunks: list[dict]) -> None:
    if not chunks:
        st.info("No chunks were retrieved.")
        return

    for index, chunk in enumerate(chunks, start=1):
        st.markdown(
            f"**Chunk {index}** — doc_id: `{chunk['doc_id']}` | page: {chunk['page_number']} | distance: {chunk['distance']:.4f}"
        )
        st.write(chunk["text"])
        st.divider()


def main() -> None:
    st.set_page_config(page_title="Fund RAG", page_icon="💼")
    st.title("Fund RAG — Retrieval-Augmented QA")
    st.markdown(
        "Ask questions about the mutual fund and ETF fact sheets, compare the RAG answer to a no-retrieval baseline, and inspect the retrieved source chunks."
    )

    question = st.text_input("Question", value="", placeholder="Ask something about the fund fact sheets")
    show_baseline = st.checkbox("Show no-retrieval baseline answer", value=False)

    if st.button("Run query") and question.strip():
        with st.spinner("Retrieving relevant chunks and querying Claude..."):
            try:
                rag_answer = rag_mod.ask_rag(question)
                retrieved_chunks = rag_mod.retrieve_chunks(question)
            except Exception as exc:
                st.error(f"Error running RAG query: {exc}")
                return

            st.subheader("RAG answer")
            st.write(rag_answer)

            st.subheader("Retrieved chunks")
            render_retrieved_chunks(retrieved_chunks)

            if show_baseline:
                with st.spinner("Querying the no-retrieval baseline..."):
                    try:
                        baseline_answer = baseline_mod.ask_baseline(question)
                    except Exception as exc:
                        st.error(f"Error running baseline query: {exc}")
                    else:
                        st.subheader("Baseline answer")
                        st.write(baseline_answer)

    elif question and not st.session_state.get("queried", False):
        st.info("Enter a question and click Run query.")


if __name__ == "__main__":
    main()
