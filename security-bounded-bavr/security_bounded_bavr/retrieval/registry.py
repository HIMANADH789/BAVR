"""Retrieval registry — maps node_ids to backends."""

from __future__ import annotations

from typing import Any

from security_bounded_bavr.core.errors import RetrievalError
from security_bounded_bavr.nodes.node import RetrievalBackend
from security_bounded_bavr.retrieval.request import RetrievalRequest
from security_bounded_bavr.retrieval.result import RetrievalResult


class RetrievalRegistry:
    def __init__(self) -> None:
        self._backends: dict[str, RetrievalBackend] = {}

    def register(self, node_id: str, backend: RetrievalBackend) -> None:
        self._backends[node_id] = backend

    def execute(self, request: RetrievalRequest) -> RetrievalResult:
        backend = self._backends.get(request.node_id)
        if backend is None:
            raise RetrievalError(f"No retrieval backend for node {request.node_id!r}")
        try:
            raw = backend.retrieve(
                request.node_id, request.operation, request.query, request.filters
            )
        except Exception as e:
            raise RetrievalError(f"Retrieval failed: {e}") from e

        # Normalize raw result
        if isinstance(raw, RetrievalResult):
            return raw
        items = raw if isinstance(raw, list) else [raw]
        return RetrievalResult(
            node_id=request.node_id,
            operation=request.operation,
            items=items,
            count=len(items),
        )
