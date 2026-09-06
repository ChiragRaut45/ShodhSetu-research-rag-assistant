"""
Given a user's question:
  1. Classify the query type (text / table / comparison)
  2. If no manual paper filter was given, try to detect a specific
     target paper mentioned in the question and restrict retrieval to it
  3. [NEW] If the question mentions a specific "Figure N", do an exact
     metadata lookup for that figure and guarantee it's included first
  4. Retrieve a wider set of candidates from ChromaDB
  5. Rerank them with a cross-encoder for actual relevance
  6. Return the final top_k chunks, formatted for the LLM prompt

The query type also adjusts retrieval behavior -- e.g. comparison
questions pull more candidates and try to ensure multiple papers are
represented, since a good comparison needs material from each source.
Comparison questions also skip paper-auto-detection entirely, since
forcing a single-paper filter would defeat the purpose of a comparison.
"""

import re
import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import TOP_K_RESULTS
from embeddings.embedder import embed_texts
from vectorstore.chroma_client import query as chroma_query, list_papers, get_by_metadata
from retrieval.query_classifier import classify_query
from retrieval.reranker import rerank_chunks
from retrieval.paper_matcher import find_target_paper

# How many candidates to pull from vector search BEFORE reranking.
# Wider than the final top_k so the reranker has real options to choose from.
CANDIDATE_POOL_SIZE = 20

_FIGURE_MENTION_PATTERN = re.compile(r"\bfig(?:ure)?\.?\s*(\d+)\b", re.IGNORECASE)


def _detect_figure_number(question: str) -> int | None:
    """Returns the figure number mentioned in the question, if any (e.g. "Figure 2" -> 2)."""
    match = _FIGURE_MENTION_PATTERN.search(question)
    return int(match.group(1)) if match else None


def _fetch_exact_figure_chunks(figure_number: int, paper_names: list[str] = None) -> list[dict]:
    """
    Exact metadata lookup (not vector similarity) for a specific figure
    number, optionally restricted to specific papers. Guarantees the
    right figure chunk is found even if it wouldn't have ranked highly
    by embedding similarity alone.
    """
    conditions = [
        {"type": {"$eq": "figure"}},
        {"figure_number": {"$eq": figure_number}}
    ]
    if paper_names:
        if len(paper_names) == 1:
            conditions.append({"paper": {"$eq": paper_names[0]}})
        else:
            conditions.append({"paper": {"$in": paper_names}})

    where = {"$and": conditions} if len(conditions) > 1 else conditions[0]

    try:
        results = get_by_metadata(where=where, limit=10)
    except Exception as e:
        print(f"[figure_matcher] Warning: exact figure lookup failed: {e}")
        return []

    documents = results.get("documents", [])
    metadatas = results.get("metadatas", [])

    return [
        {"text": doc_text, "paper": meta.get("paper"), "page": meta.get("page")}
        for doc_text, meta in zip(documents, metadatas)
    ]


def _fetch_candidates(question: str, paper_names: list[str] = None, pool_size: int = CANDIDATE_POOL_SIZE) -> list[dict]:
    question_embedding = embed_texts([question])[0]
    results = chroma_query(question_embedding, top_k=pool_size, paper_names=paper_names)

    documents = results["documents"][0]
    metadatas = results["metadatas"][0]

    return [
        {"text": doc_text, "paper": meta.get("paper"), "page": meta.get("page")}
        for doc_text, meta in zip(documents, metadatas)
    ]


def _ensure_paper_diversity(chunks: list[dict], top_k: int) -> list[dict]:
    """
    For comparison questions, a good answer needs material from more than
    one paper. If the reranked top_k all happen to come from a single
    paper, this swaps in the best-scoring chunk from an underrepresented
    paper so the LLM actually has something to compare.
    """
    papers_seen = {c["paper"] for c in chunks[:top_k]}
    if len(papers_seen) > 1 or len(papers_seen) == 0:
        return chunks[:top_k]

    # Only one paper represented -- look further down the (already reranked)
    # list for the best chunk from a different paper and swap it in last.
    for chunk in chunks[top_k:]:
        if chunk["paper"] not in papers_seen:
            result = chunks[:top_k - 1] + [chunk]
            return result

    return chunks[:top_k]  # no alternative paper found among candidates


def retrieve_relevant_chunks(question: str, top_k: int = TOP_K_RESULTS, paper_names: list[str] = None) -> list[dict]:
    """
    Returns a list of dicts like:
    [{"text": "...", "paper": "paper1.pdf", "page": 4}, ...]
    ready to be inserted into the LLM prompt with citations.

    paper_names: optional list to restrict search to specific uploaded papers
    (this is the MANUAL filter -- e.g. from UI checkboxes). If the caller
    already provided this, it takes priority and auto-detection is skipped.
    """
    query_type = classify_query(question)

    # --- Paper-aware auto-detection ---
    # Only attempt this if the caller didn't already manually restrict
    # papers, and the question isn't a cross-paper comparison (forcing a
    # single-paper filter there would defeat the point of comparing).
    auto_detected_papers = []
    if not paper_names and query_type != "comparison":
        available_papers = list_papers()
        match_result = find_target_paper(question, available_papers)
        auto_detected_papers = match_result["target_papers"]

        # --- Required debug logging ---
        print(f"[paper_matcher] question: {question!r}")
        print(f"[paper_matcher] detected paper(s): {auto_detected_papers if auto_detected_papers else None}")
        print(f"[paper_matcher] reason: {match_result['reason']}")

        if auto_detected_papers:
            paper_names = auto_detected_papers

    if not auto_detected_papers and query_type != "comparison" and not paper_names:
        print(f"[paper_matcher] no target paper detected -- using global retrieval across all papers")
    elif query_type == "comparison":
        print(f"[paper_matcher] comparison question detected -- skipping paper filter, using global retrieval")

    print(f"[retriever] paper filter applied: {bool(paper_names)}")

    # Comparison questions benefit from a wider candidate pool, since we
    # need enough material to represent multiple papers after reranking.
    pool_size = CANDIDATE_POOL_SIZE * 2 if query_type == "comparison" else CANDIDATE_POOL_SIZE

    candidates = _fetch_candidates(question, paper_names=paper_names, pool_size=pool_size)

    # --- Required debug logging ---
    papers_in_results = sorted({c["paper"] for c in candidates if c.get("paper")})
    print(f"[retriever] paper filter applied: {bool(paper_names)} ({paper_names})")
    print(f"[retriever] chunks retrieved: {len(candidates)}")
    print(f"[retriever] papers represented in results: {papers_in_results}")

    if not candidates:
        # Even with zero normal candidates, a specifically-named figure
        # might still exist via exact lookup -- don't give up yet.
        figure_number = _detect_figure_number(question)
        if figure_number is not None:
            exact_figure_chunks = _fetch_exact_figure_chunks(figure_number, paper_names=paper_names)
            print(f"[figure_matcher] question mentions Figure {figure_number}")
            print(f"[figure_matcher] exact figure chunks found: {len(exact_figure_chunks)}")
            if exact_figure_chunks:
                return exact_figure_chunks[:top_k]
        return []

    # --- Reranking (Cross-Encoder: cross-encoder/ms-marco-MiniLM-L-6-v2) ---
    # return_scores=True so we can log the actual relevance scores below --
    # this does not change what gets sent to the LLM, only what we can print.
    scored_reranked = rerank_chunks(question, candidates, top_k=len(candidates), return_scores=True)
    reranked = [chunk for chunk, score in scored_reranked]

    # --- Required debug logging: reranking detail ---
    print(f"[reranker] model: cross-encoder/ms-marco-MiniLM-L-6-v2")
    print(f"[reranker] candidates reranked: {len(scored_reranked)}")

    final_for_log = scored_reranked[:top_k] if query_type != "comparison" else scored_reranked
    for rank, (chunk, score) in enumerate(final_for_log[:top_k], start=1):
        print(f"[reranker] Rank {rank}: Paper: {chunk['paper']} | Page: {chunk['page']} | Score: {score:.4f}")

    if query_type == "comparison":
        final_chunks = _ensure_paper_diversity(reranked, top_k)
    else:
        final_chunks = reranked[:top_k]

    # --- NEW: Figure-number priority matching ---
    # If the question names a specific figure, guarantee that exact chunk
    # is included and appears FIRST -- ahead of normal text/table chunks --
    # rather than hoping vector similarity happened to rank it highly.
    figure_number = _detect_figure_number(question)
    if figure_number is not None:
        exact_figure_chunks = _fetch_exact_figure_chunks(figure_number, paper_names=paper_names)
        print(f"[figure_matcher] question mentions Figure {figure_number}")
        print(f"[figure_matcher] exact figure chunks found: {len(exact_figure_chunks)}")

        if exact_figure_chunks:
            existing_texts = {c["text"] for c in final_chunks}
            new_figure_chunks = [c for c in exact_figure_chunks if c["text"] not in existing_texts]
            final_chunks = new_figure_chunks + final_chunks
            final_chunks = final_chunks[:top_k]
            print(f"[figure_matcher] prioritized {len(new_figure_chunks)} figure chunk(s) to the front")

    print(f"[retriever] final chunks sent to LLM: {len(final_chunks)}")
    for chunk in final_chunks:
        print(f"[retriever]   -> {chunk['paper']} (page {chunk['page']})")

    return final_chunks
