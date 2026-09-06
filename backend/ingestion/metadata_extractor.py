"""
Scans a paper's already-extracted page text for a REAL, exact publication
date -- as opposed to just a venue+year like "CVPR 2023", which is not a
specific date.

Why this exists: the LLM prompt now correctly refuses to treat "CVPR 2023"
as an exact date (see llm_client.py). But some papers genuinely DO contain
a real date somewhere on page 1 (or occasionally the last page) -- e.g.:

    arXiv:2303.12345 [cs.CV] 14 Mar 2023
    Received: 12 Jan 2023 / Accepted: 3 Mar 2023 / Published: 20 Mar 2023

That text is currently just floating inside a regular text chunk, so
whether it gets retrieved for a "when was this published?" question is
pure luck (depends on vector similarity). This extractor pulls it out
explicitly and stores it as its own small, directly retrievable chunk --
same pattern as table_extractor.py.

This does NOT guess or fabricate a date. If no real date pattern is
found, no chunk is created for that paper -- the LLM's existing "say so
if not stated" rule handles that case correctly on its own.
"""

import re

MONTH_NAMES = (
    r"Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|"
    r"Jul(?:y)?|Aug(?:ust)?|Sep(?:tember)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?"
)

# Ordered roughly by how trustworthy/exact each pattern is.
DATE_PATTERNS = [
    # arXiv timestamp, e.g. "arXiv:2303.12345 [cs.CV] 14 Mar 2023"
    (
        "arxiv_timestamp",
        re.compile(
            rf"(arXiv:\s*\d{{4}}\.\d{{4,5}}(?:v\d+)?\s*\[[\w\.\-]+\]\s*(\d{{1,2}}\s+(?:{MONTH_NAMES})\.?\s+\d{{4}}))",
            re.IGNORECASE
        )
    ),
    # Explicit Received/Accepted/Published lines
    (
        "received_accepted_published",
        re.compile(
            rf"((?:Received|Accepted|Published)\s*:?\s*(?:on\s*)?"
            rf"(\d{{1,2}}\s+(?:{MONTH_NAMES})\.?\s+\d{{4}}"
            rf"|(?:{MONTH_NAMES})\.?\s+\d{{1,2}},?\s+\d{{4}}"
            rf"|\d{{4}}-\d{{2}}-\d{{2}}))",
            re.IGNORECASE
        )
    ),
    # A standalone "DD Month YYYY" or "Month DD, YYYY" near the top of the paper
    (
        "generic_date",
        re.compile(
            rf"(\b\d{{1,2}}\s+(?:{MONTH_NAMES})\.?\s+\d{{4}}\b"
            rf"|\b(?:{MONTH_NAMES})\.?\s+\d{{1,2}},?\s+\d{{4}}\b)",
            re.IGNORECASE
        )
    ),
]

# Only scan front matter and back matter -- publication dates live there,
# and scanning the whole paper would risk picking up unrelated dates
# mentioned in citations, dataset descriptions, etc.
PAGES_TO_SCAN_FROM_START = 2
PAGES_TO_SCAN_FROM_END = 1


def _pages_to_scan(pages: list[dict]) -> list[dict]:
    if len(pages) <= PAGES_TO_SCAN_FROM_START + PAGES_TO_SCAN_FROM_END:
        return pages
    front = pages[:PAGES_TO_SCAN_FROM_START]
    back = pages[-PAGES_TO_SCAN_FROM_END:]
    return front + back


def extract_metadata_chunks(pages: list[dict], paper_name: str) -> list[dict]:
    """
    pages: the same list already produced by pdf_parser.extract_text_by_page()
    Returns chunk dicts in the same shape as chunker.py / table_extractor.py.
    """
    chunks = []
    seen_values = set()  # avoid duplicate chunks for the same date on the same page

    for page_info in _pages_to_scan(pages):
        page_number = page_info["page"]
        text = page_info["text"]
        if not text:
            continue

        for pattern_name, pattern in DATE_PATTERNS:
            for match in pattern.finditer(text):
                full_match = match.group(1).strip()
                # The exact date substring is always the last capture group
                date_value = match.groups()[-1].strip()

                dedup_key = (page_number, date_value)
                if dedup_key in seen_values:
                    continue
                seen_values.add(dedup_key)

                chunks.append({
                    "id": f"{paper_name}_p{page_number}_date_{pattern_name}_{len(chunks)}",
                    "text": (
                        f"Publication date information found on page {page_number} "
                        f"of {paper_name}: \"{full_match}\""
                    ),
                    "metadata": {
                        "paper": paper_name,
                        "page": page_number,
                        "type": "metadata",
                        "field": "published_date",
                        "value": date_value,
                        "source_pattern": pattern_name
                    }
                })

    return chunks


if __name__ == "__main__":
    test_pages = [
        {"page": 1, "text": "arXiv:2303.12345 [cs.CV] 14 Mar 2023\n\nSome Paper Title\nAccepted at CVPR 2023"},
        {"page": 1, "text": "Received: 12 Jan 2023 / Accepted: 3 Mar 2023 / Published: 20 Mar 2023"},
    ]
    for p in test_pages:
        result = extract_metadata_chunks([p], "test.pdf")
        print(f"Page text: {p['text'][:60]}...")
        for r in result:
            print("  ->", r["text"], "| value:", r["metadata"]["value"])
        print()
