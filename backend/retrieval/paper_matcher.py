"""
Detects whether a user's question mentions a specific uploaded paper (or
method/model name associated with a paper), so retrieval can be
restricted to just that paper.

Matching strategy (deliberately conservative -- see notes below):

1. Normalize both the question and every paper's filename (lowercase,
   strip non-alphanumeric characters) so "TruthLens" matches
   "TruthLens.pdf" and "Capsule-Forensics" matches
   "Capsule-forensics_Using_Capsule_Networks...pdf".

2. CLUSTER near-duplicate filenames first (e.g. "paper.pdf" and
   "paper - Copy.pdf"). This matters because distinctiveness is computed
   by asking "does this token appear in more than one paper?" -- without
   clustering, two copies of the SAME paper would each cancel out the
   other's distinctive tokens, and neither would ever match anything.
   Clustering fixes that by computing distinctiveness between logical
   papers, not between individual files.

3. Build a set of "distinctive tokens" per CLUSTER: words from the
   filenames that are NOT generic domain vocabulary (e.g. "deepfake",
   "detection", "network") and that don't appear in any OTHER cluster's
   filenames. Generic/shared words are excluded on purpose -- otherwise
   almost every deepfake-detection paper would match almost every question.

4. If the question contains a cluster's distinctive token(s) and no other
   cluster matches as well or better, every filename in that cluster is
   returned as the confident target (safe, since they're the same paper).

5. If zero or multiple DIFFERENT clusters match ambiguously, return no
   target -- the caller falls back to global (unfiltered) retrieval
   rather than guess.

This is intentionally NOT fuzzy/edit-distance matching -- that would
risk confidently selecting the WRONG paper, which is worse than falling
back to global search.
"""

import re

# Common words in academic/deepfake paper titles that carry no
# identifying value on their own -- excluded so they can't cause a
# false match between unrelated papers.
GENERIC_WORDS = {
    "the", "and", "for", "using", "based", "approach", "paper", "study",
    "detection", "detecting", "network", "networks", "image", "images",
    "video", "videos", "deep", "deepfake", "deepfakes", "learning",
    "forged", "forgery", "generation", "generative", "robust",
    "generalisable", "generalizable", "architecture", "improved",
    "recurrent", "neural", "convolutional", "cnn", "survey", "case",
    "challenges", "access", "explore", "iee", "ieee", "cvpr", "cvprw",
    "copy", "part", "literature", "review", "human", "face", "faces",
    "real", "fake", "vs", "and", "to", "from", "of", "in", "on", "a", "an"
}

MIN_TOKEN_LENGTH = 3

# How similar two papers' token sets need to be (Jaccard similarity) to
# be treated as the "same paper" (e.g. an accidental duplicate upload,
# or a "- Copy" file) rather than two distinct papers.
DUPLICATE_SIMILARITY_THRESHOLD = 0.5


def _normalize(text: str) -> str:
    """Lowercase and strip everything except letters/numbers."""
    return re.sub(r"[^a-z0-9]", "", text.lower())


def _tokenize(filename: str) -> set[str]:
    """Splits a filename into lowercase word tokens (drops the extension)."""
    base = re.sub(r"\.pdf$", "", filename, flags=re.IGNORECASE)
    words = re.split(r"[^a-zA-Z0-9]+", base)
    return {w.lower() for w in words if len(w) >= MIN_TOKEN_LENGTH}


def _jaccard(a: set, b: set) -> float:
    if not a and not b:
        return 0.0
    return len(a & b) / len(a | b)


def _cluster_papers(available_papers: list[str]) -> list[list[str]]:
    """
    Groups filenames that are likely the same underlying paper (e.g.
    duplicate uploads, "- Copy" files) based on token overlap, using
    only the NON-generic tokens so shared domain buzzwords ("deepfake",
    "detection") don't cause unrelated papers to cluster together.

    Returns a list of clusters, each a list of filenames.
    """
    tokens = {
        paper: {t for t in _tokenize(paper) if t not in GENERIC_WORDS}
        for paper in available_papers
    }

    # Simple union-find via a dict mapping each paper to its cluster id
    parent = {paper: paper for paper in available_papers}

    def find(p):
        while parent[p] != p:
            p = parent[p]
        return p

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb

    papers_list = list(available_papers)
    for i in range(len(papers_list)):
        for j in range(i + 1, len(papers_list)):
            p1, p2 = papers_list[i], papers_list[j]
            similarity = _jaccard(tokens[p1], tokens[p2])
            if similarity >= DUPLICATE_SIMILARITY_THRESHOLD:
                union(p1, p2)

    clusters_map = {}
    for paper in papers_list:
        root = find(paper)
        clusters_map.setdefault(root, []).append(paper)

    return list(clusters_map.values())


def _distinctive_tokens_per_cluster(clusters: list[list[str]]) -> dict[int, set[str]]:
    """
    For each cluster (identified by its index), returns the set of tokens
    that are:
      - not in GENERIC_WORDS, and
      - unique to that cluster (not shared with any OTHER cluster)

    This is the key fix: distinctiveness is computed between clusters,
    not between individual filenames, so duplicate copies of the same
    paper no longer cancel out each other's identifying tokens.
    """
    cluster_tokens = []
    for cluster in clusters:
        combined = set()
        for paper in cluster:
            combined |= _tokenize(paper)
        cluster_tokens.append(combined)

    token_cluster_count = {}
    for tokens in cluster_tokens:
        for token in tokens:
            token_cluster_count[token] = token_cluster_count.get(token, 0) + 1

    distinctive = {}
    for i, tokens in enumerate(cluster_tokens):
        distinctive[i] = {
            t for t in tokens
            if t not in GENERIC_WORDS and token_cluster_count[t] == 1
        }
    return distinctive


def find_target_paper(question: str, available_papers: list[str]) -> dict:
    """
    Returns:
    {
        "target_papers": ["file1.pdf", "file2.pdf"] or [],
        "reason": short string explaining the decision (for logging)
    }

    target_papers is a LIST because a confident match may correspond to
    more than one uploaded file (e.g. an accidental duplicate/"- Copy"
    upload of the same paper) -- all of them are safe to include since
    they're the same underlying content. An empty list means "no
    confident match, use global retrieval."
    """
    if not available_papers:
        return {"target_papers": [], "reason": "no papers ingested yet"}

    question_normalized = _normalize(question)
    clusters = _cluster_papers(available_papers)
    distinctive_map = _distinctive_tokens_per_cluster(clusters)

    scores = {}
    for i, cluster in enumerate(clusters):
        # Direct substring check: does any file's full base name in this
        # cluster appear whole in the question? (handles short/simple
        # paper names like "TruthLens.pdf" directly, no tokenization needed)
        direct_hit = any(
            _normalize(re.sub(r"\.pdf$", "", paper, flags=re.IGNORECASE)) in question_normalized
            and len(_normalize(re.sub(r"\.pdf$", "", paper, flags=re.IGNORECASE))) > 0
            for paper in cluster
        )

        distinctive_hits = sum(
            1 for token in distinctive_map[i]
            if token in question_normalized
        )

        if direct_hit or distinctive_hits > 0:
            scores[i] = distinctive_hits + (2 if direct_hit else 0)

    if not scores:
        return {"target_papers": [], "reason": "no paper name detected in question"}

    ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)
    top_score = ranked[0][1]
    tied_top = [i for i, s in ranked if s == top_score]

    if len(tied_top) > 1:
        tied_names = [clusters[i] for i in tied_top]
        return {
            "target_papers": [],
            "reason": f"ambiguous match between different papers {tied_names} -- falling back to global search"
        }

    winning_cluster = clusters[ranked[0][0]]
    return {
        "target_papers": sorted(winning_cluster),
        "reason": f"matched distinctive token(s), score={top_score}"
        + (f" (cluster of {len(winning_cluster)} near-duplicate files)" if len(winning_cluster) > 1 else "")
    }
