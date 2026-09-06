"""
Classifies a user's question into a query type so the retriever can
adjust its strategy accordingly.

This is deliberately rule-based (keyword/pattern matching) rather than
a trained ML classifier -- for this use case it's more predictable,
needs no training data, and is trivial to explain and extend.

Types:
- "comparison": question asks to compare/contrast across papers
- "table"      : question is likely asking for a specific number/metric
                 (accuracy, score, result) that probably lives in a table
- "text"       : general conceptual/explanatory question (default)
"""

import re

COMPARISON_PATTERNS = [
    r"\bcompare\b", r"\bcomparison\b", r"\bdifference\b", r"\bdiffer\b",
    r"\bversus\b", r"\bvs\.?\b", r"\bbetter than\b", r"\bcontrast\b",
    r"\bwhich (paper|method|model|approach)\b.*\b(best|highest|better)\b"
]

TABLE_PATTERNS = [
    r"\baccuracy\b", r"\bscore\b", r"\bresult(s)?\b", r"\bf1\b",
    r"\bprecision\b", r"\brecall\b", r"\bbenchmark\b", r"\bmetric(s)?\b",
    r"\bperformance\b", r"\btable\b", r"\bhyperparameter(s)?\b",
    r"\blearning rate\b", r"\bdataset size\b", r"\btop[- ]?\d"
]


def classify_query(question: str) -> str:
    q = question.lower()

    if any(re.search(pattern, q) for pattern in COMPARISON_PATTERNS):
        return "comparison"

    if any(re.search(pattern, q) for pattern in TABLE_PATTERNS):
        return "table"

    return "text"


if __name__ == "__main__":
    tests = [
        "What accuracy did the model achieve?",
        "How does this paper's approach differ from the other one?",
        "What is the main contribution of this paper?",
        "Compare the F1 scores of both methods",
    ]
    for t in tests:
        print(f"{classify_query(t):12} <- {t}")
