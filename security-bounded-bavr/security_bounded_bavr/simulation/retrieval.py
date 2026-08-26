"""Local lexical, hashed-dense, and hybrid retrieval for NEXORA."""
from __future__ import annotations
import math
import re
from collections import Counter
from typing import Iterable
from security_bounded_bavr.simulation.types import DataItem, RetrievedItem

_TOKEN = re.compile(r"[a-z0-9_]+")

class LexicalRetriever:
    def __init__(self, items: Iterable[DataItem]) -> None:
        self.items = list(items)
        self._terms = [Counter(_TOKEN.findall(item.text.lower())) for item in self.items]
        self._df = Counter(term for terms in self._terms for term in terms)

    def search(self, query: str, top_k: int = 5, allowed_nodes: set[str] | None = None) -> list[RetrievedItem]:
        query_terms = Counter(_TOKEN.findall(query.lower()))
        scored = []
        for item, terms in zip(self.items, self._terms):
            if allowed_nodes is not None and item.node_id not in allowed_nodes:
                continue
            score = sum((1 + math.log(count)) * (1 + math.log(len(self.items) / (1 + self._df[term]))) for term, count in query_terms.items() if term in terms)
            if score:
                scored.append(self._result(item, score))
        return sorted(scored, key=lambda result: (-result.score, result.item_id))[:top_k]

    @staticmethod
    def _result(item: DataItem, score: float) -> RetrievedItem:
        return RetrievedItem(item.item_id, item.node_id, score, item.source_type, item.metadata["provenance"], dict(item.metadata))

class DenseRetriever(LexicalRetriever):
    """Dependency-free deterministic dense-like retrieval using hashed features."""
    def search(self, query: str, top_k: int = 5, allowed_nodes: set[str] | None = None) -> list[RetrievedItem]:
        query_terms = set(_TOKEN.findall(query.lower()))
        scored = []
        for item in self.items:
            if allowed_nodes is not None and item.node_id not in allowed_nodes:
                continue
            item_terms = set(_TOKEN.findall(item.text.lower()))
            score = sum(1 for term in query_terms if term in item_terms) / math.sqrt(max(1, len(query_terms) * len(item_terms)))
            if score:
                scored.append(self._result(item, score))
        return sorted(scored, key=lambda result: (-result.score, result.item_id))[:top_k]

class HybridRetriever:
    def __init__(self, items: Iterable[DataItem], lexical_weight: float = 0.6) -> None:
        self.lexical = LexicalRetriever(items)
        self.dense = DenseRetriever(items)
        self.lexical_weight = lexical_weight

    def search(self, query: str, top_k: int = 5, allowed_nodes: set[str] | None = None) -> list[RetrievedItem]:
        combined: dict[str, RetrievedItem] = {}
        for result in self.lexical.search(query, top_k * 2, allowed_nodes):
            combined[result.item_id] = result
        for result in self.dense.search(query, top_k * 2, allowed_nodes):
            previous = combined.get(result.item_id)
            score = (self.lexical_weight * previous.score if previous else 0.0) + ((1 - self.lexical_weight) * result.score)
            combined[result.item_id] = RetrievedItem(result.item_id, result.node_id, score, result.source_type, result.provenance, result.metadata)
        return sorted(combined.values(), key=lambda result: (-result.score, result.item_id))[:top_k]
