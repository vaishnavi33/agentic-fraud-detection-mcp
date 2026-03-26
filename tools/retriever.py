from __future__ import annotations

import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

from utils import PolicyChunk


def _chunk_text(text: str, *, max_chars: int = 800) -> list[str]:
    """
    Splits unstructured policy text into semi-stable chunks.
    Prefers paragraph boundaries but falls back to fixed-size splits.
    """
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    chunks: list[str] = []
    for para in paragraphs:
        if len(para) <= max_chars:
            chunks.append(para)
            continue
        # Too large: split by sentences-ish boundaries, then by fixed char length.
        sentences = re.split(r"(?<=[.!?])\s+", para)
        buf = ""
        for s in sentences:
            if not s:
                continue
            if len(buf) + len(s) + 1 > max_chars:
                if buf.strip():
                    chunks.append(buf.strip())
                buf = s
            else:
                buf = f"{buf} {s}".strip()
        if buf.strip():
            chunks.append(buf.strip())
    return chunks


@dataclass(frozen=True)
class PolicyDocument:
    filename: str
    chunks: list[str]


class Retriever:
    """
    Simple keyword-based retriever (no vector DB).

    Strategy:
    - build query keywords from transaction fields + risk signal names
    - score each chunk by keyword match counts
    - return top-k chunks with stable citations
    """

    def __init__(self, policies_dir: str | Path) -> None:
        self.policies_dir = Path(policies_dir)
        self.documents: list[PolicyDocument] = []
        self._load_documents()

    def _load_documents(self) -> None:
        if not self.policies_dir.exists():
            raise FileNotFoundError(f"Policies directory not found: {self.policies_dir}")
        for p in sorted(self.policies_dir.glob("*.txt")):
            text = p.read_text(encoding="utf-8", errors="ignore")
            chunks = _chunk_text(text)
            self.documents.append(PolicyDocument(filename=p.name, chunks=chunks))

    @staticmethod
    def _tokenize(s: str) -> set[str]:
        return set(re.findall(r"[a-zA-Z0-9_]+", s.lower()))

    def _build_query_keywords(self, tx: dict[str, Any], risk_signals: dict[str, bool]) -> set[str]:
        country = str(tx.get("country", "")).strip()
        merchant_category = str(tx.get("merchant_category", "")).strip()
        description = str(tx.get("description", "")).strip()

        keywords: set[str] = set()
        keywords |= self._tokenize(country)
        keywords |= self._tokenize(merchant_category)
        keywords |= self._tokenize(description)
        keywords |= set(risk_signals.keys())

        # Add a few semantic-like keywords commonly present in policy text.
        keywords |= {"high", "risk", "fraud", "transaction", "night", "unusual", "frequency", "country"}
        return {k for k in keywords if k}

    def retrieve(
        self,
        *,
        tx: dict[str, Any],
        risk_signals: dict[str, bool],
        top_k: int = 5,
        max_chars_total: int = 3000,
    ) -> list[PolicyChunk]:
        keywords = self._build_query_keywords(tx, risk_signals)

        scored: list[tuple[int, PolicyChunk]] = []
        for doc in self.documents:
            for i, chunk in enumerate(doc.chunks):
                chunk_tokens = self._tokenize(chunk)
                score = sum(1 for kw in keywords if kw in chunk_tokens)
                if score <= 0:
                    continue
                citation = f"policies/{doc.filename}#chunk_{i}"
                scored.append((score, PolicyChunk(citation=citation, content=chunk)))

        scored.sort(key=lambda x: x[0], reverse=True)
        selected: list[PolicyChunk] = []
        total_chars = 0
        for _, chunk in scored:
            if len(selected) >= top_k:
                break
            if total_chars + len(chunk.content) > max_chars_total:
                break
            selected.append(chunk)
            total_chars += len(chunk.content)

        return selected

