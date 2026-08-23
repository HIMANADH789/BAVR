"""Tests for memory."""

from bavr_agents.memory.working import WorkingMemory
from bavr_agents.memory.ephemeral import EphemeralMemory


def test_working_memory_add_get():
    mem = WorkingMemory()
    mem.add("key1", "value1")
    assert mem.get("key1") == "value1"
    assert mem.get("missing", "default") == "default"


def test_working_memory_clear():
    mem = WorkingMemory()
    mem.add("k1", "v1")
    mem.add("k2", "v2")
    assert len(mem) == 2
    mem.clear()
    assert len(mem) == 0
    assert mem.get("k1") is None


def test_working_memory_persistence():
    """WorkingMemory persists across operations."""
    mem = WorkingMemory()
    mem.add("x", 42)
    mem.add("y", [1, 2, 3])
    assert mem.get("x") == 42
    assert mem.get("y") == [1, 2, 3]
    assert set(mem.keys()) == {"x", "y"}


def test_ephemeral_memory():
    mem = EphemeralMemory()
    mem.add("temp", "data")
    assert mem.get("temp") == "data"
    snap = mem.snapshot()
    assert snap == {"temp": "data"}
    mem.clear()
    assert mem.get("temp") is None
