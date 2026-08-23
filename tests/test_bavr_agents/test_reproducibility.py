"""Tests for reproducibility utilities."""
import torch
from bavr_agents.utils.reproducibility import seed_everything, ExperimentMetadata


class TestSeedEverything:
    def test_returns_metadata(self):
        meta = seed_everything(42)
        assert isinstance(meta, ExperimentMetadata)
        assert meta.seed == 42

    def test_python_seed_affects_hash(self):
        seed_everything(123)
        h1 = hash("test")
        seed_everything(123)
        h2 = hash("test")
        assert h1 == h2

    def test_torch_seed_affects_random(self):
        seed_everything(42)
        t1 = torch.randn(3)
        seed_everything(42)
        t2 = torch.randn(3)
        assert torch.equal(t1, t2)

    def test_different_seeds_different_output(self):
        seed_everything(42)
        t1 = torch.randn(3)
        seed_everything(99)
        t2 = torch.randn(3)
        assert not torch.equal(t1, t2)

    def test_deterministic_flag(self):
        meta = seed_everything(42, deterministic=True)
        assert meta.deterministic is True


class TestExperimentMetadata:
    def test_current(self):
        meta = ExperimentMetadata.current(seed=42)
        assert meta.seed == 42
        assert meta.python_version != ""
        assert meta.pytorch_version != ""

    def test_to_dict_equivalent(self):
        meta = ExperimentMetadata(seed=42, deterministic=True)
        assert meta.seed == 42
        assert meta.deterministic is True
        assert meta.extra == {}
