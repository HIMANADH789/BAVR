"""Tests for LifecycleMemory with expiration and capacity."""
from bavr_agents.memory.lifecycle import (
    LifecycleMemory,
    MemoryItem,
    ExpirationPolicy,
)


class TestLifecycleMemory:
    def test_add_and_get(self):
        mem = LifecycleMemory()
        mem.add("k1", "v1")
        assert mem.get("k1") == "v1"

    def test_get_default(self):
        mem = LifecycleMemory()
        assert mem.get("missing", "default") == "default"

    def test_remove(self):
        mem = LifecycleMemory()
        mem.add("k1", "v1")
        mem.remove("k1")
        assert mem.get("k1") is None

    def test_clear(self):
        mem = LifecycleMemory()
        mem.add("k1", "v1")
        mem.add("k2", "v2")
        mem.clear()
        assert len(mem) == 0

    def test_len(self):
        mem = LifecycleMemory()
        mem.add("k1", "v1")
        mem.add("k2", "v2")
        assert len(mem) == 2

    def test_contains(self):
        mem = LifecycleMemory()
        mem.add("k1", "v1")
        assert "k1" in mem
        assert "k2" not in mem

    def test_keys(self):
        mem = LifecycleMemory()
        mem.add("k1", "v1")
        mem.add("k2", "v2")
        assert mem.keys() == ["k1", "k2"]

    def test_snapshot(self):
        mem = LifecycleMemory()
        mem.add("k1", "v1")
        snap = mem.snapshot()
        assert snap == {"k1": "v1"}

    def test_get_item(self):
        mem = LifecycleMemory()
        mem.add("k1", "v1", source="test")
        item = mem.get_item("k1")
        assert item is not None
        assert item.value == "v1"
        assert item.source == "test"

    def test_created_cycle_tracked(self):
        mem = LifecycleMemory(current_cycle=3)
        mem.add("k1", "v1")
        item = mem.get_item("k1")
        assert item.created_cycle == 3

    def test_update_existing_key(self):
        mem = LifecycleMemory()
        mem.add("k1", "v1")
        mem.add("k1", "v2")
        assert mem.get("k1") == "v2"
        assert len(mem) == 1

    # --- Capacity tests ---

    def test_fifo_capacity(self):
        mem = LifecycleMemory(capacity=2, policy=ExpirationPolicy.FIFO)
        mem.add("k1", "v1")
        mem.add("k2", "v2")
        mem.add("k3", "v3")  # Should evict k1
        assert len(mem) == 2
        assert mem.get("k1") is None
        assert mem.get("k2") == "v2"
        assert mem.get("k3") == "v3"

    def test_capacity_none_unlimited(self):
        mem = LifecycleMemory(capacity=None)
        for i in range(100):
            mem.add(f"k{i}", f"v{i}")
        assert len(mem) == 100

    # --- TTL tests ---

    def test_ttl_expiration(self):
        mem = LifecycleMemory(policy=ExpirationPolicy.TTL)
        mem.add("k1", "v1", expires_cycle=5)
        mem.set_cycle(3)
        assert mem.get("k1") == "v1"  # Not yet expired
        mem.set_cycle(6)
        assert mem.get("k1") is None  # Expired

    def test_ttl_not_expired_at_boundary(self):
        mem = LifecycleMemory(policy=ExpirationPolicy.TTL)
        mem.add("k1", "v1", expires_cycle=5)
        mem.set_cycle(5)
        assert mem.get("k1") == "v1"  # Exactly at boundary

    def test_ttl_no_expiration_set(self):
        mem = LifecycleMemory(policy=ExpirationPolicy.TTL)
        mem.add("k1", "v1")  # No expires_cycle
        mem.set_cycle(1000)
        assert mem.get("k1") == "v1"

    # --- Metadata tests ---

    def test_metadata(self):
        mem = LifecycleMemory()
        mem.add("k1", "v1", metadata={"importance": "high"})
        item = mem.get_item("k1")
        assert item.metadata["importance"] == "high"

    def test_snapshot_empty(self):
        mem = LifecycleMemory()
        assert mem.snapshot() == {}
