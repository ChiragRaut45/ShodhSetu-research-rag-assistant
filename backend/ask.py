
"""
End-to-end session-isolated query pipeline.

Question -> Classification -> Supabase retrieval
-> Reranking -> Gemini answer generation
-> Citation validation
"""

import sys
import os

sys.path.append(
    os.path.dirname(os.path.abspath(__file__))
)

from retrieval.retriever import retrieve_relevant_chunks
from retrieval.query_classifier import classify_query

from generation.llm_client import generate_answer
from generation.validator import validate_answer

from vectorstore.supabase_client import require_active_session


# ==========================================
# DETAILED QUESTION ANSWERING
# ==========================================

def ask_question_detailed(
    question: str,
    session_id: str,
    paper_names: list[str] = None
) -> dict:

    require_active_session(session_id)

    question = question.strip()

    if not question:
        raise ValueError("Question cannot be empty.")

    query_type = classify_query(question)

    # Retrieve current session's relevant chunks
    chunks = retrieve_relevant_chunks(
        question=question,
        session_id=session_id,
        paper_names=paper_names
    )

    if not chunks:

        return {
            "answer": (
                "No relevant content found. "
                "Have you uploaded any PDFs yet?"
            ),
            "sources": [],
            "query_type": query_type,
            "warning": None
        }

    require_active_session(session_id)

    # Generate grounded answer using Gemini
    answer = generate_answer(
        question,
        chunks
    )

    # Validate citations
    validation = validate_answer(
        answer,
        chunks
    )

    # Deduplicate sources
    seen = set()
    sources = []

    for chunk in chunks:

        key = (
            chunk["paper"],
            chunk["page"]
        )

        if key not in seen:

            seen.add(key)

            excerpt = chunk["text"][:280].strip()

            if len(chunk["text"]) > 280:
                excerpt += "..."

            sources.append({
                "paper": chunk["paper"],
                "page": chunk["page"],
                "excerpt": excerpt
            })

    require_active_session(session_id)

    return {
        "answer": answer,
        "sources": sources,
        "query_type": query_type,
        "warning": validation["warning"]
    }


# ==========================================
# SIMPLE QUESTION ANSWERING
# ==========================================

def ask_question(
    question: str,
    session_id: str,
    paper_names: list[str] = None
) -> str:

    result = ask_question_detailed(
        question=question,
        session_id=session_id,
        paper_names=paper_names
    )

    return result["answer"]
