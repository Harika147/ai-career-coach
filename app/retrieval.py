"""Lightweight RAG layer: BM25 keyword retrieval over the bundled CSV datasets.

Deliberately dependency-light (no vector DB, no embedding model download) so the
app runs anywhere. Swap this module for a real vector store (Chroma/pgvector)
without touching the rest of the app.
"""

import csv
import re
from pathlib import Path

from rank_bm25 import BM25Okapi

DATA_DIR = Path(__file__).resolve().parent.parent / "data"

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def _tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


class BM25Store:
    """A tiny searchable document store backed by one CSV file."""

    def __init__(self, csv_path: Path):
        self.rows: list[dict] = []
        with open(csv_path, newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                self.rows.append(row)
        corpus = [_tokenize(" ".join(r.values())) for r in self.rows]
        self._bm25 = BM25Okapi(corpus)

    def search(self, query: str, k: int = 8) -> list[dict]:
        tokens = _tokenize(query)
        if not tokens:
            return []
        scores = self._bm25.get_scores(tokens)
        ranked = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
        return [self.rows[i] for i in ranked[:k] if scores[i] > 0]


# Loaded once at import time; both files are small.
salary_store = BM25Store(DATA_DIR / "salary_benchmarks.csv")
questions_store = BM25Store(DATA_DIR / "interview_questions.csv")


def format_rows(rows: list[dict]) -> str:
    """Render retrieved rows as readable lines for the model's context."""
    if not rows:
        return "No matching records found."
    return "\n".join(
        " | ".join(f"{key}: {value}" for key, value in row.items()) for row in rows
    )
