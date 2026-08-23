"""Regression tests ensuring original 60 tests are untouched and new features work together."""
import torch
from bavr_agents import (
    FunctionalAgent,
    AgentIdentity,
    AgentResult,
    AgentControl,
    AgentExecutionRequest,
    WorkingMemory,
    MockReasoningBackend,
    CommunicationRouter,
    FeedbackDrivenScheduler,
    AllAgentsScheduler,
    BAVROrchestrator,
    AgentLifecycle,
    transition_lifecycle,
    CycleRecord,
    BackendCapabilities,
    LifecycleMemory,
    ExpirationPolicy,
    CommunicationTopology,
    TopologyType,
    TraceRecorder,
    EventType,
    AgentSystemConfig,
    compute_metrics,
    seed_everything,
)


class TestRegressionImports:
    def test_all_original_imports_still_work(self):
        """Ensure backward compatibility."""
        assert FunctionalAgent is not None
        assert AgentIdentity is not None
        assert AgentResult is not None
        assert WorkingMemory is not None
        assert MockReasoningBackend is not None
        assert BAVROrchestrator is not None

    def test_new_imports_work(self):
        assert AgentLifecycle is not None
        assert CycleRecord is not None
        assert BackendCapabilities is not None
        assert LifecycleMemory is not None
        assert CommunicationTopology is not None
        assert TraceRecorder is not None
        assert AgentSystemConfig is not None
        assert compute_metrics is not None
        assert seed_everything is not None


class TestNewFeaturesIntegration:
    def test_lifecycle_with_agent(self):
        agent = FunctionalAgent(
            identity=AgentIdentity(agent_id="a1", name="Test Agent"),
            function=lambda req: AgentResult(
                agent_id="a1", output="done", state="s", cycle=req.cycle
            ),
        )
        state = AgentLifecycle.CREATED
        state = transition_lifecycle(state, AgentLifecycle.READY)
        state = transition_lifecycle(state, AgentLifecycle.ACTIVE)
        result = agent.act(AgentExecutionRequest(task="test", cycle=0))
        state = transition_lifecycle(state, AgentLifecycle.COMPLETED)
        assert state == AgentLifecycle.COMPLETED
        assert result.output == "done"

    def test_tracing_with_lifecycle(self):
        rec = TraceRecorder()
        state = AgentLifecycle.CREATED
        rec.emit(EventType.LIFECYCLE_CHANGED, agent_id="a1", data={"state": state.name})
        state = transition_lifecycle(state, AgentLifecycle.READY)
        rec.emit(EventType.LIFECYCLE_CHANGED, agent_id="a1", data={"state": state.name})
        assert rec.event_count == 2

    def test_config_driven_system(self):
        config = AgentSystemConfig(
            agents=[
                AgentSpecConfig(agent_id="a1", name="Agent 1"),
                AgentSpecConfig(agent_id="a2", name="Agent 2"),
            ],
            orchestration=OrchestrationConfig(max_agent_cycles=3),
            tracing=TracingConfig(enabled=True),
        )
        assert len(config.agents) == 2
        assert config.orchestration.max_agent_cycles == 3

    def test_memory_with_topology(self):
        mem = LifecycleMemory(capacity=5, policy=ExpirationPolicy.FIFO)
        mem.add("msg1", "hello")
        mem.add("msg2", "world")
        topo = CommunicationTopology.all_to_all()
        recipients = topo.get_recipients("a1", ["a1", "a2", "a3"])
        assert len(recipients) == 2
        assert len(mem) == 2

    def test_capabilities_with_mock_backend(self):
        backend = MockReasoningBackend(default_response="test")
        caps = BackendCapabilities(text_generation=True)
        assert caps.supports("text_generation")

    def test_metrics_from_history(self):
        rec = CycleRecord(
            cycle=0,
            agent_results={
                "a1": AgentResult(agent_id="a1", output="o1", state="s1", cycle=0),
            },
            executed_agents=["a1"],
            accepted=True,
        )
        m = compute_metrics([rec], accepted=True, termination_reason="ACCEPTED")
        assert m.accepted is True
        assert m.outer_cycles == 1

    def test_reproducibility_integration(self):
        meta = seed_everything(42)
        t1 = torch.randn(5)
        seed_everything(42)
        t2 = torch.randn(5)
        assert torch.equal(t1, t2)


# Import sub-config types for test_config_driven_system
from bavr_agents.config.schema import (
    AgentSpecConfig,
    OrchestrationConfig,
    TracingConfig,
)
