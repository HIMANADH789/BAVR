"""Tests for StateMapping."""

import pytest
from bavr_adapters.core.mapping import StateMapping
from bavr_adapters.core.errors import MappingError


class TestStateMapping:
    def test_from_ids(self):
        m = StateMapping.from_ids(["agent_A", "agent_B", "agent_C"])
        assert m.num_units == 3
        assert m.external_ids == ["agent_A", "agent_B", "agent_C"]
        assert m.bavr_indices == [0, 1, 2]

    def test_forward_lookup(self):
        m = StateMapping.from_ids(["a", "b", "c"])
        assert m.external_id_to_bavr_index("a") == 0
        assert m.external_id_to_bavr_index("c") == 2

    def test_reverse_lookup(self):
        m = StateMapping.from_ids(["a", "b", "c"])
        assert m.bavr_index_to_external_id(1) == "b"

    def test_unknown_id_raises(self):
        m = StateMapping.from_ids(["a", "b"])
        with pytest.raises(MappingError):
            m.external_id_to_bavr_index("unknown")

    def test_invalid_index_raises(self):
        m = StateMapping.from_ids(["a", "b"])
        with pytest.raises(MappingError):
            m.bavr_index_to_external_id(5)

    def test_mismatched_lengths(self):
        with pytest.raises(MappingError):
            StateMapping(external_ids=["a", "b"], bavr_indices=[0])

    def test_custom_mapping(self):
        m = StateMapping(
            external_ids=["x", "y"],
            bavr_indices=[0, 1],
            reverse_lookup={"x": 0, "y": 1},
        )
        assert m.num_units == 2
