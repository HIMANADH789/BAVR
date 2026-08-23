"""Tests for diagnostics."""

import torch

from bavr.core.types import BAVRState, Discrepancy, Trajectory, AttributionResult
from bavr.diagnostics.trajectory import ConvergenceMonitor
from bavr.diagnostics.stability import StabilityMonitor
from bavr.diagnostics.responsibility import ResponsibilityDiagnostics
from bavr.diagnostics.correction import CorrectionDiagnostics


def make_trajectory(num_steps=3, d=16):
    """Create a synthetic trajectory for testing."""
    traj = Trajectory()
    for k in range(num_steps + 1):
        traj.states.append(BAVRState(hidden=torch.randn(4, d) * (1.0 / (k + 1)), step=k))
        traj.accepted_flags.append(k == num_steps)

    for k in range(num_steps):
        traj.discrepancies.append(Discrepancy(values=torch.tensor([1.0 / (k + 1)])))
        traj.responsibilities.append(
            AttributionResult(node_scores=torch.softmax(torch.randn(4), dim=0))
        )
        traj.correction_seeds.append(torch.randn(4, d) * 0.1)
        traj.transported_corrections.append(torch.randn(4, d) * 0.1)
        traj.diagnostics.append({})

    return traj


class TestConvergenceMonitor:
    def test_analyze(self):
        traj = make_trajectory()
        monitor = ConvergenceMonitor()
        metrics = monitor.analyze(traj)
        assert len(metrics.residual_trajectory) == 3
        assert metrics.converged is True
        assert metrics.acceptance_iteration is not None

    def test_to_dict(self):
        traj = make_trajectory()
        metrics = ConvergenceMonitor().analyze(traj)
        d = metrics.to_dict()
        assert "mean_residual" in d
        assert "converged" in d


class TestStabilityMonitor:
    def test_normal_trajectory(self):
        traj = make_trajectory()
        monitor = StabilityMonitor()
        metrics = monitor.analyze(traj)
        assert metrics.nan_detected is False
        assert metrics.inf_detected is False

    def test_nan_detection(self):
        traj = make_trajectory()
        traj.states[1] = BAVRState(
            hidden=torch.full((4, 16), float("nan")), step=1
        )
        metrics = StabilityMonitor().analyze(traj)
        assert metrics.nan_detected is True


class TestResponsibilityDiagnostics:
    def test_analyze(self):
        traj = make_trajectory()
        diag = ResponsibilityDiagnostics()
        metrics = diag.analyze(traj)
        assert len(metrics.entropy_trajectory) == 3
        assert metrics.mean_entropy > 0


class TestCorrectionDiagnostics:
    def test_analyze(self):
        traj = make_trajectory()
        diag = CorrectionDiagnostics()
        metrics = diag.analyze(traj)
        assert len(metrics.seed_norms) == 3
        assert metrics.mean_seed_norm > 0
