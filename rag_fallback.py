"""rag_fallback.py -- numpy-only TF-IDF retriever (same API as member 3's Retriever).

Used ONLY when scikit-learn/scipy cannot be imported (e.g. Windows application-control
policy blocks scipy DLLs). It reproduces member 3's tfidf mode: char n-grams (2-4),
smooth idf, l2 normalisation, cosine similarity over index/chunks.jsonl.
Formal evaluation (Recall@3 etc.) should still use member 3's official Retriever.
"""
from __future__ import annotations

import json
import math
import re
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
_WS = re.compile(r"\s\s+")


def _ngrams(text: str, lo: int = 2, hi: int = 4):
    text = _WS.sub(" ", text.lower())
    for n in range(lo, hi + 1):
        for i in range(len(text) - n + 1):
            yield text[i : i + n]


class FallbackRetriever:
    def __init__(self, mode: str = "tfidf", index_path: str | Path = ROOT / "index" / "chunks.jsonl") -> None:
        if mode != "tfidf":
            raise ValueError("fallback retriever supports tfidf mode only")
        path = Path(index_path)
        if not path.exists():
            raise FileNotFoundError(f"Index not found: {path}. First run: python build_index.py")
        self.chunks = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
        if not self.chunks:
            raise ValueError("Index is empty")
        self.mode = mode
        counts = [Counter(_ngrams(f"{c['title']}。{c['text']}")) for c in self.chunks]
        df = Counter()
        for c in counts:
            df.update(c.keys())
        self.vocab = {t: i for i, t in enumerate(sorted(df))}
        n = len(counts)
        self.idf = np.zeros(len(self.vocab))
        for t, i in self.vocab.items():
            self.idf[i] = math.log((1 + n) / (1 + df[t])) + 1.0
        self.vectors = np.vstack([self._vectorize(c) for c in counts])

    def _vectorize(self, counter: Counter) -> np.ndarray:
        vec = np.zeros(len(self.vocab))
        for t, c in counter.items():
            i = self.vocab.get(t)
            if i is not None:
                vec[i] = c * self.idf[i]
        norm = np.linalg.norm(vec)
        return vec / norm if norm > 0 else vec

    def retrieve(self, query: str, top_k: int = 3) -> list[dict]:
        if not isinstance(query, str) or not query.strip():
            return []
        if top_k < 1:
            raise ValueError("top_k must be >= 1")
        scores = self.vectors @ self._vectorize(Counter(_ngrams(query)))
        order = np.argsort(-scores, kind="stable")[: min(top_k, len(self.chunks))]
        return [{**self.chunks[int(i)], "score": round(float(scores[int(i)]), 5)} for i in order]
