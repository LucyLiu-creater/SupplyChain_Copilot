from __future__ import annotations
"""Member 3 retrieval API; does NOT generate LLM answers or make decisions.

Default tfidf mode is a no-download smoke test. Use embedding mode for the
semantic retrieval experiment once sentence-transformers is installed.
"""
import json
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

ROOT = Path(__file__).resolve().parent


class Retriever:
    def __init__(
        self,
        mode: str = "tfidf",
        index_path: str | Path = ROOT / "index" / "chunks.jsonl",
        model_name: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
    ) -> None:
        self.index_path = Path(index_path)
        if not self.index_path.exists():
            raise FileNotFoundError(f"Index not found: {self.index_path}. First run: python build_index.py")
        self.chunks = [json.loads(line) for line in self.index_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        if not self.chunks:
            raise ValueError("Index is empty")
        texts = [f"{c['title']}。{c['text']}" for c in self.chunks]
        self.mode = mode
        if mode == "tfidf":
            self.vectorizer = TfidfVectorizer(analyzer="char", ngram_range=(2, 4))
            self.vectors = self.vectorizer.fit_transform(texts)
        elif mode == "embedding":
            try:
                from sentence_transformers import SentenceTransformer
            except ImportError as exc:
                raise ImportError("Install sentence-transformers: pip install -r requirements-embedding.txt") from exc
            self.model = SentenceTransformer(model_name)
            self.vectors = self.model.encode(texts, normalize_embeddings=True)
        else:
            raise ValueError("mode must be 'tfidf' or 'embedding'")

    def retrieve(self, query: str, top_k: int = 3) -> list[dict]:
        if not isinstance(query, str) or not query.strip():
            return []
        if top_k < 1:
            raise ValueError("top_k must be >= 1")
        if self.mode == "tfidf":
            query_vec = self.vectorizer.transform([query])
            scores = cosine_similarity(query_vec, self.vectors)[0]
        else:
            query_vec = self.model.encode([query], normalize_embeddings=True)[0]
            scores = np.asarray(self.vectors) @ query_vec
        order = np.argsort(-scores, kind="stable")[: min(top_k, len(self.chunks))]
        return [
            {**self.chunks[int(i)], "score": round(float(scores[int(i)]), 5)}
            for i in order
        ]


def retrieve_context(query: str, top_k: int = 3, mode: str = "tfidf") -> list[dict]:
    """Easy integration entrypoint; reuse Retriever() for many queries instead."""
    return Retriever(mode=mode).retrieve(query, top_k=top_k)
