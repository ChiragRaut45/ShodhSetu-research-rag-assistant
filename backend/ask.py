"""
End-to-end query pipeline:

  question -> classify -> retrieve + rerank -> generate grounded answer
  -> validate citations

Run this after you've ingested at least one PDF with ingest.py.
"""

import sys
import os

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from retrieval.retriever import retrieve_relevant_chunks
from retrieval.query_classifier import classify_query
from generation.llm_client import generate_answer
from generation.validator import validate_answer


def ask_question_detailed(question: str, paper_names: list[str] = None) -> dict:
    """
    Returns a structured result:
    {
        "answer": "...",
        "sources": [{"paper": "paper1.pdf", "page": 4, "excerpt": "..."}, ...],
        "query_type": "text" | "table" | "comparison",
        "warning": str or None
    }
    """
    query_type = classify_query(question)
    chunks = retrieve_relevant_chunks(question, paper_names=paper_names)

    if not chunks:
        return {
            "answer": "No relevant content found. Have you ingested any PDFs yet?",
            "sources": [],
            "query_type": query_type,
            "warning": None
        }

    answer = generate_answer(question, chunks)
    validation = validate_answer(answer, chunks)

    # Deduplicate sources (multiple chunks can come from the same page),
    # keeping a short excerpt so the UI can show "why" a source was cited
    seen = set()
    sources = []
    for c in chunks:
        key = (c["paper"], c["page"])
        if key not in seen:
            seen.add(key)
            excerpt = c["text"][:280].strip()
            if len(c["text"]) > 280:
                excerpt += "..."
            sources.append({"paper": c["paper"], "page": c["page"], "excerpt": excerpt})

    return {
        "answer": answer,
        "sources": sources,
        "query_type": query_type,
        "warning": validation["warning"]
    }


def ask_question(question: str) -> str:
    """Simple string-only version, kept for command-line use."""
    result = ask_question_detailed(question)
    return result["answer"]


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print('Usage: python ask.py "your question here"')
    else:
        question = sys.argv[1]
        print(f"Q: {question}\n")
        result = ask_question_detailed(question)
        print(f"[Query type: {result['query_type']}]\n")
        print(result["answer"])
        if result["warning"]:
            print(f"\n⚠ {result['warning']}")
