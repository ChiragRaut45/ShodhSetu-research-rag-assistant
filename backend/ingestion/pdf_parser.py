"""
Extracts raw text from a PDF, page by page, using PyMuPDF (fitz).

This is the Step-1 (text-only) parser. Table and image extraction
are separate modules added later (table_extractor.py, image_captioner.py).
"""

import fitz  # PyMuPDF


def extract_text_by_page(pdf_path: str) -> list[dict]:
    """
    Returns a list of dicts, one per page:
    [{"page": 1, "text": "..."}, {"page": 2, "text": "..."}, ...]

    Keeping page numbers attached here is important -- this is what
    lets us cite "page 4" later when answering a question.
    """
    doc = fitz.open(pdf_path)
    pages = []

    for page_number in range(len(doc)):
        page = doc[page_number]
        text = page.get_text("text")
        pages.append({
            "page": page_number + 1,  # human-friendly, 1-indexed
            "text": text.strip()
        })

    doc.close()
    return pages


if __name__ == "__main__":
    # Quick manual test: run this file directly with a sample PDF path
    import sys
    if len(sys.argv) < 2:
        print("Usage: python pdf_parser.py <path_to_pdf>")
    else:
        result = extract_text_by_page(sys.argv[1])
        print(f"Extracted {len(result)} pages.")
        print("First page preview:\n", result[0]["text"][:300])
