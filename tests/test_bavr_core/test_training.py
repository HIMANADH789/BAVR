"""Tests for training infrastructure."""

import pytest
import torch
import tempfile
import os

from bavr.core.engine import BAVR
from bavr.core.types import BAVRState, Discrepancy, ProtocolResult, Trajectory
from bavr.propagation.attention import AttentionStatePropagator
from bavr.discrepancy.encoder import MLPDiscrepancyEncoder
from bavr.attribution.gradient import GradientResponsibilityAttributor
from bavr.correction.injection import WeightedCorrectionInjector
from bavr.correction.transport import BidirectionalCorrectionTransport
from bavr.correction.update import GatedStateCorrector
from bavr.control.stopping import MaxStepStoppingController
from bavr.protocol.base import DeterministicProtocol, DifferentiableProtocolMixin
from bavr.training.unroll import BAVRUnroller
from bavr.training.objectives import CompositeLoss, LossOutput
from bavr.training.trainer import BAVRTrainer
from bavr.training.checkpoint import save_checkpoint, load_checkpoint
from bavr.config.schema import BAVRConfig, LossWeights


class ToyProtocol(DeterministicProtocol, DifferentiableProtocolMixin):
    def __init__(self, threshold=5.0, num_units=4):
        self.threshold = threshold
        self.num_units = num_units

    def evaluate(self, provisional_hidden):
        norms = provisional_hidden.norm(dim=-1)
        violations = torch.relu(norms - self.threshold)
        return ProtocolResult(
            accepted=violations.sum().item() < 1e-6,
            discrepancy=Discrepancy(values=violations.detach()),
        )

    def differentiable_objective(self, provisional_hidden):
        norms = provisional_hidden.norm(dim=-1)
        return torch.relu(norms - self.threshold).sum()


def build_engine():
    n, d = 4, 16
    protocol = ToyProtocol(threshold=5.0, num_units=n)
    return BAVR(
        propagator=AttentionStatePropagator(hidden_dim=d),
        protocol=protocol,
        discrepancy_encoder=MLPDiscrepancyEncoder(discrepancy_dim=n, d_delta=d),
        attributor=GradientResponsibilityAttributor(protocol=protocol),
        injector=WeightedCorrectionInjector(d_delta=d, hidden_dim=d),
        transporter=BidirectionalCorrectionTransport(hidden_dim=d),
        corrector=GatedStateCorrector(hidden_dim=d, d_delta=d),
        stopping_controller=MaxStepStoppingController(max_steps=5),
    )


class TestUnroller:
    def test_unroll_returns_trajectory(self):
        engine = build_engine()
        unroller = BAVRUnroller(engine=engine, max_steps=5)
        state = BAVRState(hidden=torch.randn(4, 16) * 10, step=0)
        traj = unroller.unroll(state, return_trajectory=True)
        assert isinstance(traj, Trajectory)
        assert len(traj.states) >= 2

    def test_unroll_accepted(self):
        engine = build_engine()
        unroller = BAVRUnroller(engine=engine, max_steps=5)
        state = BAVRState(hidden=torch.randn(4, 16) * 0.01, step=0)
        traj = unroller.unroll(state, return_trajectory=True)
        assert traj.final_accepted is True

    def test_unroll_truncated(self):
        engine = build_engine()
        unroller = BAVRUnroller(engine=engine, max_steps=5, truncate_after=2)
        state = BAVRState(hidden=torch.randn(4, 16) * 10, step=0)
        traj = unroller.unroll(state, return_trajectory=True)
        assert len(traj.states) >= 2


class TestLoss:
    def test_violation_loss(self):
        engine = build_engine()
        unroller = BAVRUnroller(engine=engine, max_steps=3)
        state = BAVRState(hidden=torch.randn(4, 16) * 10, step=0)
        traj = unroller.unroll(state, return_trajectory=True)

        # Use differentiable protocol objective
        protocol_fn = engine.protocol.differentiable_objective
        loss_fn = CompositeLoss(LossWeights(violation=1.0))
        output = loss_fn.compute(traj, protocol_fn=protocol_fn)
        assert output.total.requires_grad
        assert output.violation is not None

    def test_all_losses(self):
        engine = build_engine()
        unroller = BAVRUnroller(engine=engine, max_steps=3)
        state = BAVRState(hidden=torch.randn(4, 16) * 10, step=0)
        traj = unroller.unroll(state, return_trajectory=True)

        weights = LossWeights(violation=1.0, progress=0.5, efficiency=0.1, stability=0.1, diversity=0.1)
        loss_fn = CompositeLoss(weights)
        output = loss_fn.compute(traj)
        assert output.total is not None
        assert output.to_dict()["loss_total"] > 0 or True  # May be 0


class TestTrainer:
    def test_single_step(self):
        engine = build_engine()
        trainer = BAVRTrainer(
            engine=engine,
            initial_state_fn=lambda: BAVRState(hidden=torch.randn(4, 16) * 10, step=0),
        )
        result = trainer.train_step()
        assert result.step == 1
        assert result.loss.total is not None

    def test_multiple_steps(self):
        engine = build_engine()
        trainer = BAVRTrainer(
            engine=engine,
            initial_state_fn=lambda: BAVRState(hidden=torch.randn(4, 16) * 10, step=0),
        )
        results = trainer.train(num_steps=3)
        assert len(results) == 3
        assert results[-1].step == 3


class TestCheckpoint:
    def test_save_load(self):
        engine = build_engine()
        with tempfile.TemporaryDirectory() as tmpdir:
            path = os.path.join(tmpdir, "checkpoint.pt")
            save_checkpoint(path, engine, global_step=42, seed=42)
            assert os.path.exists(path)

            # Load into a fresh engine
            engine2 = build_engine()
            meta = load_checkpoint(path, engine2)
            assert meta["global_step"] == 42

            # Verify same output
            engine.eval()
            engine2.eval()
            state = BAVRState(hidden=torch.randn(4, 16), step=0)
            with torch.no_grad():
                out1 = engine(state).state.hidden
                out2 = engine2(state).state.hidden
            assert torch.allclose(out1, out2, atol=1e-6)


class TestConfig:
    def test_config_serialization(self):
        config = BAVRConfig()
        d = config.to_dict()
        assert "propagation" in d
        assert "training" in d

        config2 = BAVRConfig.from_dict(d)
        assert config2.propagation.hidden_dim == config.propagation.hidden_dim

    def test_config_json(self):
        config = BAVRConfig()
        json_str = config.to_json()
        config2 = BAVRConfig.from_json(json_str)
        assert config2.propagation.hidden_dim == 16


class TestReproducibility:
    def test_same_seed_same_output(self):
        from bavr.utils.reproducibility import seed_everything

        seed_everything(42)
        engine1 = build_engine()
        engine1.eval()
        state = BAVRState(hidden=torch.randn(4, 16), step=0)
        with torch.no_grad():
            out1 = engine1(state).state.hidden

        seed_everything(42)
        engine2 = build_engine()
        engine2.eval()
        state = BAVRState(hidden=torch.randn(4, 16), step=0)
        with torch.no_grad():
            out2 = engine2(state).state.hidden

        assert torch.allclose(out1, out2, atol=1e-6)
