"""Retrieval-Augmented Generation over the markdown knowledge base.

Documents are chunked by heading, then ranked with BM25 (a strong lexical baseline that needs
no embedding API). The ``Retriever`` interface makes it easy to swap in a vector store or a
hybrid (BM25 + embeddings) retriever later.
"""
from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

STOPWORDS = set("a an and are as at be by for from how in is it of on or the to what which with we our do does".split())


def _stem(token: str) -> str:
    """Tiny suffix stripper (starts -> start, defined -> defin) so word forms match."""
    for suffix in ("ing", "ed", "es", "s"):
        if len(token) > len(suffix) + 3 and token.endswith(suffix):
            return token[: -len(suffix)]
    return token


def tokenize(text: str) -> list[str]:
    return [_stem(t) for t in re.findall(r"[a-z0-9]+", text.lower()) if t not in STOPWORDS]


@dataclass
class Chunk:
    source: str
    heading: str
    text: str


def chunk_markdown(path: Path) -> list[Chunk]:
    chunks: list[Chunk] = []
    heading, buf = path.stem, []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith("#"):
            if "".join(buf).strip():
                chunks.append(Chunk(path.name, heading, " ".join(buf).strip()))
            heading, buf = line.lstrip("# ").strip(), []
        elif line.strip():
            buf.append(line.strip())
    if "".join(buf).strip():
        chunks.append(Chunk(path.name, heading, " ".join(buf).strip()))
    return chunks


class BM25Retriever:
    def __init__(self, kb_dir: Path, k1: float = 1.5, b: float = 0.75):
        self.chunks = [c for p in sorted(Path(kb_dir).glob("*.md")) for c in chunk_markdown(p)]
        # title + heading are repeated to weight them above body text (a simple field boost)
        self.docs = [tokenize(f"{c.source[:-3].replace('_', ' ')} {c.heading} {c.heading} {c.text}") for c in self.chunks]
        self.k1, self.b = k1, b
        self.avgdl = sum(map(len, self.docs)) / max(len(self.docs), 1)
        df = Counter(t for d in self.docs for t in set(d))
        n = len(self.docs)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}

    def search(self, query: str, k: int = 3) -> list[dict]:
        q = tokenize(query)
        scored = []
        for chunk, doc in zip(self.chunks, self.docs, strict=True):
            tf = Counter(doc)
            score = 0.0
            for term in q:
                if term in tf:
                    f = tf[term]
                    score += self.idf[term] * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * len(doc) / self.avgdl))
            if score > 0:
                scored.append((score, chunk))
        scored.sort(key=lambda x: x[0], reverse=True)
        return [{"source": c.source, "heading": c.heading, "text": c.text, "score": round(s, 3)} for s, c in scored[:k]]
