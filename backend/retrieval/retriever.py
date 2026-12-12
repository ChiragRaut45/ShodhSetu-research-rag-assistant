
"""
Session-isolated research paper retrieval using Supabase pgvector.

Features:
- Semantic vector search
- Automatic paper detection
- Manual paper filtering
- Exact figure matching
- Cross-encoder reranking
- Comparison-based retrieval
- Paper diversity
"""

import re
import sys
import os

sys.path.append(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
)

from config import TOP_K_RESULTS
from embeddings.embedder import embed_texts

from vectorstore.supabase_client import (
    query as supabase_query,
    list_papers,
    get_figure_chunks,
    require_active_session
)

from retrieval.query_classifier import classify_query
from retrieval.reranker import rerank_chunks
from retrieval.paper_matcher import find_target_paper


CANDIDATE_POOL_SIZE = 20

_FIGURE_MENTION_PATTERN = re.compile(
    r"\bfig(?:ure)?\.?\s*(\d+)\b",
    re.IGNORECASE
)


# ==========================================
# 1. DETECT FIGURE NUMBER
# ==========================================

def _detect_figure_number(question: str) -> int | None:

    match = _FIGURE_MENTION_PATTERN.search(question)

    return int(match.group(1)) if match else None


# ==========================================
# 2. EXACT FIGURE RETRIEVAL
# ==========================================

def _fetch_exact_figure_chunks(
    figure_number,
    session_id,
    paper_names=None
):

    results = get_figure_chunks(
        figure_number=figure_number,
        session_id=session_id,
        paper_names=paper_names,
        limit=10
    )

    return [
        {
            "text": row["text"],
            "paper": row["paper"],
            "page": row["page"]
        }
        for row in results
    ]


# ==========================================
# 3. VECTOR SIMILARITY SEARCH
# ==========================================

def _fetch_candidates(
    question,
    session_id,
    paper_names=None,
    pool_size=CANDIDATE_POOL_SIZE
):

    question_embedding = embed_texts([question])[0]

    results = supabase_query(
        query_embedding=question_embedding,
        session_id=session_id,
        top_k=pool_size,
        paper_names=paper_names
    )

    return [
        {
            "text": row["text"],
            "paper": row["paper"],
            "page": row["page"]
        }
        for row in results
    ]


# ==========================================
# 4. ENSURE PAPER DIVERSITY
# ==========================================

def _ensure_paper_diversity(chunks, top_k):

    if top_k <= 1:
        return chunks[:top_k]

    papers_seen = {
        chunk["paper"]
        for chunk in chunks[:top_k]
    }

    if len(papers_seen) != 1:
        return chunks[:top_k]

    for chunk in chunks[top_k:]:

        if chunk["paper"] not in papers_seen:

            return chunks[:top_k - 1] + [chunk]

    return chunks[:top_k]


# ==========================================
# 5. MAIN RETRIEVAL PIPELINE
# ==========================================

def retrieve_relevant_chunks(
    question: str,
    session_id: str,
    top_k: int = TOP_K_RESULTS,
    paper_names: list[str] = None
) -> list[dict]:

    require_active_session(session_id)

    if top_k <= 0:
        return []

    query_type = classify_query(question)

    print(f"[retriever] Query type: {query_type}")

    # --------------------------------------
    # Validate selected papers
    # --------------------------------------

    available_papers = list_papers(session_id)

    if not available_papers:
        return []

    if paper_names:

        paper_names = [
            paper for paper in paper_names
            if paper in available_papers
        ]

        # Never fall back to all papers if the
        # requested paper selection is invalid.
        if not paper_names:
            return []

    # --------------------------------------
    # Automatic paper detection
    # --------------------------------------

    if not paper_names and query_type != "comparison":

        match_result = find_target_paper(
            question,
            available_papers
        )

        detected_papers = match_result["target_papers"]

        if detected_papers:

            paper_names = [
                paper for paper in detected_papers
                if paper in available_papers
            ] or None

        print(
            f"[paper_matcher] Detected papers: "
            f"{paper_names}"
        )

        print(
            f"[paper_matcher] Reason: "
            f"{match_result['reason']}"
        )

    # --------------------------------------
    # Candidate pool selection
    # --------------------------------------

    if query_type == "comparison":

        pool_size = CANDIDATE_POOL_SIZE * 2

    else:

        pool_size = CANDIDATE_POOL_SIZE

    print(
        f"[retriever] Candidate pool: {pool_size}"
    )

    # --------------------------------------
    # Semantic retrieval from Supabase
    # --------------------------------------

    candidates = _fetch_candidates(
        question=question,
        session_id=session_id,
        paper_names=paper_names,
        pool_size=pool_size
    )

    print(
        f"[retriever] Retrieved "
        f"{len(candidates)} candidates"
    )

    # --------------------------------------
    # Exact figure retrieval
    # --------------------------------------

    figure_number = _detect_figure_number(question)

    exact_figure_chunks = []

    if figure_number is not None:

        exact_figure_chunks = _fetch_exact_figure_chunks(
            figure_number=figure_number,
            session_id=session_id,
            paper_names=paper_names
        )

        print(
            f"[figure_matcher] Figure {figure_number}: "
            f"{len(exact_figure_chunks)} matches"
        )

    if not candidates:

        return exact_figure_chunks[:top_k]

    # --------------------------------------
    # Cross-encoder reranking
    # --------------------------------------

    scored_reranked = rerank_chunks(
        question,
        candidates,
        top_k=len(candidates),
        return_scores=True
    )

    reranked = [
        chunk for chunk, score in scored_reranked
    ]

    print(
        f"[reranker] Reranked "
        f"{len(reranked)} candidates"
    )

    for rank, (chunk, score) in enumerate(
        scored_reranked[:top_k],
        start=1
    ):

        print(
            f"[reranker] Rank {rank}: "
            f"Page {chunk['page']} | "
            f"Score: {score:.4f}"
        )

    # --------------------------------------
    # Comparison-based paper diversity
    # --------------------------------------

    if query_type == "comparison":

        final_chunks = _ensure_paper_diversity(
            reranked,
            top_k
        )

    else:

        final_chunks = reranked[:top_k]

    # --------------------------------------
    # Prioritize exact figure matches
    # --------------------------------------

    if exact_figure_chunks:

        combined = exact_figure_chunks + final_chunks

        unique_chunks = []
        seen = set()

        for chunk in combined:

            key = (
                chunk["paper"],
                chunk["page"],
                chunk["text"]
            )

            if key not in seen:

                seen.add(key)
                unique_chunks.append(chunk)

        final_chunks = unique_chunks[:top_k]

    require_active_session(session_id)

    print(
        f"[retriever] Final chunks: "
        f"{len(final_chunks)}"
    )

    return final_chunks
