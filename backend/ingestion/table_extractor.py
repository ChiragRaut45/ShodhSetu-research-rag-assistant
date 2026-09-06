"""
Extracts tables from a PDF using pdfplumber and converts each numeric
result into its own small, atomic, STRUCTURED chunk -- instead of
letting table numbers get buried inside a large paragraph-style text
chunk alongside other, unrelated numbers.

Why this specific structure:
A table row like:
    Evaluation Setting: Video-level | Accuracy (%): 99.23
gets turned into a chunk whose TEXT reads naturally (for embedding and
for the LLM to read), e.g.:
    "Table on page 4 (table 1) - Evaluation Setting: Video-level —
     Accuracy (%): 99.23"
and whose METADATA carries the same information in structured form:
    {"paper": ..., "page": 4, "type": "table", "table": 1,
     "metric": "Accuracy (%)", "value": "99.23", "row": 2}

Each chunk represents ONE metric/value pair. If a row reports multiple
numeric results (e.g. both Accuracy and F1-score in the same row), it
becomes multiple chunks -- one per number -- so each result stays
precisely isolated and never gets confused with a different metric or
a different row's value.

This is intentionally SEPARATE from the existing text chunker
(chunker.py is untouched) -- table chunks are added ALONGSIDE the
existing page-text chunks, not instead of them.
"""

import re
import pdfplumber

MIN_COLUMNS = 2   # a "table" with only 1 column usually isn't a real table
MIN_ROWS = 2      # need at least a header row + one data row

# A cell counts as a "value" (a metric result) if, once cleaned, it looks
# purely numeric (with optional decimal point, minus sign, thousands
# separators, or a trailing % sign). This deliberately does NOT match
# free-text cells that merely contain a number somewhere inside a
# sentence, to avoid misclassifying descriptive cells as values.
_VALUE_PATTERN = re.compile(r"^-?\d[\d,]*(\.\d+)?%?$")


def _clean_cell(cell) -> str:
    if cell is None:
        return ""
    return str(cell).replace("\n", " ").strip()


def _is_value_cell(cell: str) -> bool:
    return bool(_VALUE_PATTERN.match(cell.strip()))


def extract_table_chunks(pdf_path: str, paper_name: str) -> list[dict]:
    """
    Returns a list of chunk dicts in the SAME shape chunker.py already
    produces (id / text / metadata), so they can be added via the
    existing add_chunks() function with no changes needed elsewhere.
    """
    chunks = []

    with pdfplumber.open(pdf_path) as pdf:
        for page_number, page in enumerate(pdf.pages, start=1):
            try:
                tables = page.extract_tables()
            except Exception as e:
                print(f"  [table_extractor] Warning: failed to extract tables on page {page_number}: {e}")
                continue

            for table_index, table in enumerate(tables):
                if not table or len(table) < MIN_ROWS:
                    continue

                header = [_clean_cell(c) for c in table[0]]
                if len(header) < MIN_COLUMNS or not any(header):
                    continue  # doesn't look like a real table -- skip

                for row_index, row in enumerate(table[1:], start=1):
                    cells = [_clean_cell(c) for c in row]
                    if not any(cells):
                        continue  # fully empty row

                    # Split this row's cells into "label" cells (descriptive,
                    # non-numeric) and "value" cells (the actual metric results).
                    label_pairs = []
                    value_cells = []  # list of (metric_name, value)

                    for col_name, cell_value in zip(header, cells):
                        if not col_name or not cell_value:
                            continue
                        if _is_value_cell(cell_value):
                            value_cells.append((col_name, cell_value))
                        else:
                            label_pairs.append(f"{col_name}: {cell_value}")

                    context_str = ", ".join(label_pairs)
                    table_id = table_index + 1

                    if value_cells:
                        # One chunk PER metric/value pair found in this row --
                        # this is what keeps e.g. "Accuracy: 99.23" from ever
                        # being confused with "Accuracy: 100.00" from a
                        # different row, even if both appear on the same page.
                        for col_index, (metric_name, value) in enumerate(value_cells):
                            text = (
                                f"Table on page {page_number} (table {table_id})"
                                + (f" - {context_str}" if context_str else "")
                                + f" — {metric_name}: {value}"
                            )
                            chunks.append({
                                "id": f"{paper_name}_p{page_number}_table{table_id}_row{row_index}_col{col_index}",
                                "text": text,
                                "metadata": {
                                    "paper": paper_name,
                                    "page": page_number,
                                    "type": "table",
                                    "table": table_id,
                                    "row": row_index,
                                    "metric": metric_name,
                                    "value": value
                                }
                            })
                    elif context_str:
                        # No clearly numeric cell in this row -- still keep a
                        # fallback chunk so the row's descriptive content
                        # isn't silently dropped, just without metric/value.
                        text = f"Table on page {page_number} (table {table_id}) - {context_str}"
                        chunks.append({
                            "id": f"{paper_name}_p{page_number}_table{table_id}_row{row_index}",
                            "text": text,
                            "metadata": {
                                "paper": paper_name,
                                "page": page_number,
                                "type": "table",
                                "table": table_id,
                                "row": row_index,
                                "metric": "",
                                "value": ""
                            }
                        })

    return chunks


if __name__ == "__main__":
    import sys
    if len(sys.argv) < 2:
        print("Usage: python table_extractor.py <path_to_pdf>")
    else:
        result = extract_table_chunks(sys.argv[1], "test.pdf")
        print(f"Extracted {len(result)} structured table chunks.\n")
        for r in result[:20]:
            print(" ", r["text"])
            print("    metadata:", r["metadata"])
