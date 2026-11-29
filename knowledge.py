"""knowledge.py - Block 4 (RAG): keyword retrieval (BM25) over the shop's own documents in docs/.

Why BM25 and not embeddings: the documents are short and full of exact words customers use ("tune-up",
"refund", "Saturday"), BM25 needs no second model, costs 0 tokens and gives the same ranking on every run.

1. split: every "## " section of docs/*.md is one chunk with an id like services.md#2 (file + section number)
2. score: BM25 between the question and every chunk
3. return the top K chunks above a minimum score, each with its id so the model can cite it
"""
import math
import re
from functools import lru_cache

import config

STOP = {"a", "an", "the", "is", "are", "do", "does", "i", "my", "you", "your", "of", "for", "to", "in", "on",
        "and", "or", "what", "how", "much", "can", "it", "at", "be", "me", "we", "this", "that", "with", "there"}
K1, B = 1.5, 0.75


def tokenize(text):
    words = re.findall(r"[a-z0-9]+", text.lower())
    out = []
    for w in words:
        if w in STOP:
            continue
        if len(w) > 4 and w.endswith("s"):      # tiny stemmer: "brakes" -> "brake", "refunds" -> "refund"
            w = w[:-1]
        out.append(w)
    return out


@lru_cache(maxsize=1)
def load_chunks(docs_dir=None):
    docs_dir = docs_dir or config.DOCS_DIR
    chunks = []
    for path in sorted(docs_dir.glob("*.md")):
        title, current, n = "", None, 0
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.startswith("# "):
                title = line[2:].strip()
            elif line.startswith("## "):
                n += 1
                current = {"id": f"{path.name}#{n}", "title": title, "heading": line[3:].strip(), "body": []}
                chunks.append(current)
            elif line.strip() and current is not None:
                current["body"].append(line.strip())
    for c in chunks:
        c["text"] = f"{c['heading']}: {' '.join(c['body'])}"
        # the heading counts twice: it says best what the chunk is about
        c["terms"] = tokenize(c["heading"] + " " + c["heading"] + " " + " ".join(c["body"]))
    return tuple(chunks)


def search(query, k=config.RAG_TOP_K, min_score=config.RAG_MIN_SCORE):
    """Return [(chunk_id, score, text)] best first."""
    chunks = load_chunks()
    q = tokenize(query)
    if not q:
        return []
    n = len(chunks)
    avg_len = sum(len(c["terms"]) for c in chunks) / n
    df = {t: sum(1 for c in chunks if t in c["terms"]) for t in set(q)}
    scored = []
    for c in chunks:
        length = len(c["terms"])
        s = 0.0
        for t in q:
            tf = c["terms"].count(t)
            if not tf:
                continue
            idf = math.log(1 + (n - df[t] + 0.5) / (df[t] + 0.5))
            s += idf * tf * (K1 + 1) / (tf + K1 * (1 - B + B * length / avg_len))
        if s >= min_score:
            scored.append((c["id"], round(s, 2), c["text"]))
    scored.sort(key=lambda x: -x[1])
    return scored[:k]
