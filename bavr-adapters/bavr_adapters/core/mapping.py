"""External ↔ BAVR unit mapping.

Every adapter must be able to explain:
    which external object → which BAVR unit
and:
    which BAVR unit → which external object
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Sequence

from bavr_adapters.core.errors import MappingError


@dataclass
class StateMapping:
    """Bidirectional mapping between external IDs and BAVR unit indices.

    Attributes:
        external_ids:      Ordered list of external identifiers, one per BAVR unit.
        bavr_indices:      Ordered list of BAVR unit indices [0, 1, ..., N-1].
        reverse_lookup:    Mapping from external_id → bavr_index.
        metadata:          Per-unit metadata.
    """

    external_ids: list[str]
    bavr_indices: list[int]
    reverse_lookup: dict[str, int] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if len(self.external_ids) != len(self.bavr_indices):
            raise MappingError(
                f"external_ids length ({len(self.external_ids)}) != "
                f"bavr_indices length ({len(self.bavr_indices)})"
            )
        # Build reverse lookup
        if not self.reverse_lookup:
            self.reverse_lookup = {
                eid: idx for eid, idx in zip(self.external_ids, self.bavr_indices)
            }

    @classmethod
    def from_ids(cls, external_ids: Sequence[str]) -> StateMapping:
        """Create a simple sequential mapping from external IDs."""
        return cls(
            external_ids=list(external_ids),
            bavr_indices=list(range(len(external_ids))),
        )

    def external_id_to_bavr_index(self, external_id: str) -> int:
        """Look up the BAVR unit index for an external ID."""
        if external_id not in self.reverse_lookup:
            raise MappingError(
                f"Unknown external_id: {external_id!r}. "
                f"Known: {list(self.reverse_lookup.keys())}"
            )
        return self.reverse_lookup[external_id]

    def bavr_index_to_external_id(self, index: int) -> str:
        """Look up the external ID for a BAVR unit index."""
        if index < 0 or index >= len(self.external_ids):
            raise MappingError(
                f"Invalid BAVR index {index}. Valid range: [0, {len(self.external_ids) - 1}]"
            )
        return self.external_ids[index]

    @property
    def num_units(self) -> int:
        return len(self.external_ids)

    def __repr__(self) -> str:
        return f"StateMapping(units={self.num_units}, ids={self.external_ids})"
