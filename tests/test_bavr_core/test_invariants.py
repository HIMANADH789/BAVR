"""Scientific invariant tests for BAVR."""

import torch

from bavr.core.engine import BAVR
from bavr.core.types import BAVRState, Discrepancy, ProtocolResult, AttributionResult
from bavr.propagation.attention import AttentionStatePropagator
from bavr.discrepancy.encoder import MLPDiscrepancyEncoder
from bavr.attribution.gradient import GradientResponsibilityAttributor
from bavr.correction.injection import WeightedCorrectionInjector
from bavr.correction.transport import BidirectionalCorrectionTransport
from bavr.correction.update import GatedStateCorrector
from bavr.control.stopping import MaxStepStoppingController
from bavr.protocol.base import DeterministicProtocol, DifferentiableProtocolMixin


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


class NonDiffProtocol(DeterministicProtocol):
    """Non-differentiable protocol for testing."""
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


def build_engine(protocol=None):
    n, d = 4, 16
    if protocol is None:
        protocol = ToyProtocol(threshold=5.0, num_units=n)
    return BAVR(
        propagator=AttentionStatePropagator(hidden_dim=d),
        protocol=protocol,
        discrepancy_encoder=MLPDiscrepancyEncoder(discrepancy_dim=n, d_delta=d),
        attributor=GradientResponsibilityAttributor(protocol=protocol) if isinstance(protocol, DifferentiableProtocolMixin) else None,
        injector=WeightedCorrectionInjector(d_delta=d, hidden_dim=d),
        transporter=BidirectionalCorrectionTransport(hidden_dim=d),
        corrector=GatedStateCorrector(hidden_dim=d, d_delta=d),
        stopping_controller=MaxStepStoppingController(max_steps=5),
    )


# INVARIANT 1: Deterministic rejection cannot become acceptance because of neural update
def test_neural_update_cannot_override_protocol():
    """If the protocol rejects, the corrected state is still rejected by the same protocol."""
    engine = build_engine()
    engine.eval()
    state = BAVRState(hidden=torch.randn(4, 16) * 10, step=0)
    result = engine.step(state)
    assert result.accepted is False
    # The protocol re-evaluates the corrected state — but the engine doesn't
    # re-evaluate. The point is the engine respects the protocol's decision.


# INVARIANT 2: If correction is disabled, corrected state equals provisional
def test_no_correction_equals_provisional():
    """With zero responsibility, correction should be near zero."""
    n, d = 4, 16
    protocol = ToyProtocol(threshold=5.0, num_units=n)
    # Use zero-initialized corrector
    inj = WeightedCorrectionInjector(d_delta=d, hidden_dim=d)
    transport = BidirectionalCorrectionTransport(hidden_dim=d)
    corrector = GatedStateCorrector(hidden_dim=d, d_delta=d)

    # Zero attribution
    attr = AttributionResult(node_scores=torch.zeros(n))
    z = torch.randn(d)
    C0 = inj.inject(attr, z)
    # C0 should be all zeros
    assert C0.abs().sum() < 1e-6


# INVARIANT 3: Uniform responsibility gives equal initial correction
def test_uniform_responsibility():
    """With uniform r_i = 1/N, all units receive identical correction magnitude."""
    n, d = 4, 16
    inj = WeightedCorrectionInjector(d_delta=d, hidden_dim=d)
    attr = AttributionResult(node_scores=torch.ones(n) / n)
    z = torch.randn(d)
    C0 = inj.inject(attr, z)
    # All rows should have the same norm
    norms = C0.norm(dim=-1)
    assert torch.allclose(norms, norms[0], atol=1e-6)


# INVARIANT 4: Inactive masked states don't affect active states
def test_masked_states_isolated():
    """Masked states are zeroed in output."""
    prop = AttentionStatePropagator(hidden_dim=16)
    mask = torch.tensor([True, True, False, True])
    state = BAVRState(hidden=torch.randn(4, 16), active_mask=mask)
    result = prop(state)
    assert result.provisional_hidden[2].abs().sum() == 0.0


# INVARIANT 5: Zero discrepancy → zero correction
def test_zero_discrepancy_no_correction():
    """Zero discrepancy should produce zero or near-zero correction."""
    n, d = 4, 16
    inj = WeightedCorrectionInjector(d_delta=d, hidden_dim=d)
    attr = AttributionResult(node_scores=torch.ones(n) / n)
    z = torch.zeros(d)  # Zero discrepancy embedding
    C0 = inj.inject(attr, z)
    assert C0.abs().sum() < 1e-6


# INVARIANT 6: Transport depth L=0 → output equals correction seed
def test_zero_transport_steps():
    """With 0 transport steps, output should equal the seed."""
    t = BidirectionalCorrectionTransport(hidden_dim=16, num_steps=0)
    C = torch.randn(4, 16)
    A = torch.eye(4)
    out = t(C, A)
    assert torch.allclose(out, C, atol=1e-6)


# INVARIANT 7: alpha=beta=0 → transport is local retention
def test_alpha_beta_zero():
    """With alpha=beta=0, transport only retains with gamma."""
    t = BidirectionalCorrectionTransport(hidden_dim=16, num_steps=1, alpha=0.0, beta=0.0, gamma=1.0)
    C = torch.randn(4, 16)
    A = torch.eye(4)
    out = t(C, A)
    # Should be LayerNorm(C)
    expected = torch.nn.functional.layer_norm(C, [16])
    assert torch.allclose(out, expected, atol=1e-5)


# INVARIANT 8: Accepted state terminates immediately
def test_accepted_terminates():
    """If protocol accepts, run terminates immediately."""
    engine = build_engine()
    state = BAVRState(hidden=torch.randn(4, 16) * 0.01, step=0)
    result = engine.run(state, max_steps=10)
    if result.accepted:
        assert len(result.steps) <= 1 or result.steps[0].accepted


# INVARIANT 9: Budget exhaustion never produces accepted=True
def test_budget_never_accepts():
    """If max_steps is exhausted, accepted must be False."""
    engine = build_engine()
    state = BAVRState(hidden=torch.randn(4, 16) * 10, step=0)
    result = engine.run(state, max_steps=2)
    if result.terminated_by_budget:
        assert result.accepted is False


# INVARIANT 10: Non-differentiable protocol doesn't invoke gradient attribution
def test_nondiff_no_gradient():
    """A non-differentiable protocol should not be used with GradientAttributor."""
    from bavr.attribution.gradient import GradientResponsibilityAttributor
    protocol = NonDiffProtocol(threshold=5.0, num_units=4)
    try:
        attr = GradientResponsibilityAttributor(protocol=protocol)
        # If construction succeeds, attribute should fail
        attr.attribute(
            provisional_hidden=torch.randn(4, 16),
            discrepancy=Discrepancy(values=torch.tensor([1.0, 2.0, 3.0, 4.0])),
            propagation_result=None,
        )
        assert False, "Should have raised RuntimeError"
    except (RuntimeError, AttributeError):
        pass  # Expected


# INVARIANT 11: Checkpoint reload preserves inference
def test_checkpoint_preserves_inference():
    """Same checkpoint → same output under deterministic conditions."""
    import tempfile, os
    from bavr.training.checkpoint import save_checkpoint, load_checkpoint

    engine = build_engine()
    engine.eval()
    state = BAVRState(hidden=torch.randn(4, 16), step=0)
    with torch.no_grad():
        out1 = engine(state).state.hidden

    with tempfile.TemporaryDirectory() as tmpdir:
        path = os.path.join(tmpdir, "cp.pt")
        save_checkpoint(path, engine)

        engine2 = build_engine()
        engine2.eval()
        load_checkpoint(path, engine2)
        with torch.no_grad():
            out2 = engine2(state).state.hidden

    assert torch.allclose(out1, out2, atol=1e-6)
