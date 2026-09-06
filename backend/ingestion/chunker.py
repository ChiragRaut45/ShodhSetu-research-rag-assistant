"""
Splits page-level text into smaller overlapping chunks suitable for embedding.

Why overlap matters: if a sentence/idea gets cut at a chunk boundary,
overlap ensures it still appears fully in at least one chunk.
"""

import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import CHUNK_SIZE, CHUNK_OVERLAP


def chunk_pages(pages: list[dict], paper_name: str) -> list[dict]:
    """
    Input: output of extract_text_by_page()
    Output: list of chunk dicts ready for embedding, e.g.:
    [{
        "id": "paper1_p1_c0",
        "text": "...",
        "metadata": {"paper": "paper1.pdf", "page": 1, "type": "text"}
    }, ...]
    """
    chunks = []

    for page_info in pages:
        page_num = page_info["page"]
        text = page_info["text"]

        if not text:
            continue

        start = 0
        chunk_index = 0

        while start < len(text):
            end = start + CHUNK_SIZE
            chunk_text = text[start:end]

            chunks.append({
                "id": f"{paper_name}_p{page_num}_c{chunk_index}",
                "text": chunk_text,
                "metadata": {
                    "paper": paper_name,
                    "page": page_num,
                    "type": "text"
                }
            })

            start += CHUNK_SIZE - CHUNK_OVERLAP
            chunk_index += 1

    return chunks
