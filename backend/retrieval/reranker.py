"""
Reranks initially-retrieved chunks using a cross-encoder model.

Why this matters: vector similarity search (what ChromaDB does) is fast
but approximate -- it compares independently-computed embeddings. A
cross-encoder looks at the question and each chunk TOGETHER and scores
how relevant they actually are to each other, which is slower but
noticeably more accurate. So the pattern is:

  1. Vector search retrieves a wider net of candidates (e.g. top 20)
  2. Cross-encoder reranks those candidates and we keep only the best few

This two-stage approach is standard in production RAG systems -- vector
search alone often ranks "similar-sounding but off-topic" chunks too
highly.
"""

from sentence_transformers import CrossEncoder

_reranker = None

RERANKER_MODEL_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2"


def get_reranker():
    global _reranker
    if _reranker is None:
        _reranker = CrossEncoder(RERANKER_MODEL_NAME)
    return _reranker


def rerank_chunks(question: str, chunks: list[dict], top_k: int, return_scores: bool = False):
    """
    chunks: list of {"text", "paper", "page"} (candidates from vector search)

    By default returns the top_k chunks re-ordered by actual relevance to
    the question (unchanged behavior -- existing callers keep working).

    If return_scores=True, instead returns a list of (chunk, score) tuples
    for the same top_k, so callers can log the actual relevance scores.
    """
    if not chunks:
        return []

    model = get_reranker()

    pairs = [[question, chunk["text"]] for chunk in chunks]
    scores = model.predict(pairs)

    scored_chunks = list(zip(scores, chunks))
    scored_chunks.sort(key=lambda x: x[0], reverse=True)

    top = scored_chunks[:top_k]

    if return_scores:
        return [(chunk, float(score)) for score, chunk in top]

    return [chunk for score, chunk in top]
