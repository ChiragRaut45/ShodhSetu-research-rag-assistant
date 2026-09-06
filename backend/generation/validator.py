"""
Validates the LLM's generated answer against the chunks it was actually
given, catching one specific, common failure mode: the model citing a
page number that was never in its retrieved context (a hallucinated
citation).

This does NOT verify factual correctness of the answer's content -- that
would require another LLM call or human review. It's a narrower, cheap
check: "does every page number mentioned in the answer text actually
correspond to a source we gave it?"
"""

import re


def extract_cited_pages(answer_text: str) -> set[int]:
    """Finds page numbers mentioned in the answer, e.g. 'page 9' or 'p. 12'."""
    matches = re.findall(r"\bp(?:age)?\.?\s*(\d+)\b", answer_text, re.IGNORECASE)
    return {int(m) for m in matches}


def validate_answer(answer_text: str, retrieved_chunks: list[dict]) -> dict:
    """
    Returns:
    {
        "is_valid": bool,
        "warning": str or None   -- shown to the user if something looks off
    }
    """
    if not retrieved_chunks:
        return {"is_valid": True, "warning": None}

    valid_pages = {c["page"] for c in retrieved_chunks if c.get("page") is not None}
    cited_pages = extract_cited_pages(answer_text)

    hallucinated = cited_pages - valid_pages

    if hallucinated:
        pages_str = ", ".join(str(p) for p in sorted(hallucinated))
        return {
            "is_valid": False,
            "warning": (
                f"Note: the answer mentions page(s) {pages_str}, which weren't "
                f"in the retrieved context -- double-check that detail against "
                f"the source PDF before relying on it."
            )
        }

    return {"is_valid": True, "warning": None}
