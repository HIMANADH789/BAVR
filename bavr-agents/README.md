# bavr-agents

Generic agent framework with BAVR-native orchestration.

`bavr-agents` provides the semantic agent layer of the BAVR ecosystem:

- **Agent lifecycle** (`AgentLifecycle`, `transition_lifecycle`)
- **Agent abstractions** (`Agent`, `FunctionalAgent`, `LLMAgent`)
- **Reasoning backend** (`ReasoningBackend`, `MockReasoningBackend`)
- **Backend capabilities** (`BackendCapabilities`)
- **Memory** (`WorkingMemory`, `EphemeralMemory`, `LifecycleMemory`)
- **Semantic communication** (`CommunicationRouter`, `CommunicationTopology`)
- **Custom BAVR-native orchestrator** (`BAVROrchestrator`)
- **Tracing** (`TraceRecorder`, `TraceEvent`, `EventType`)
- **Evaluation metrics** (`OrchestrationMetrics`, `compute_metrics`)
- **Configuration** (`AgentSystemConfig`)
- **Reproducibility** (`seed_everything`, `ExperimentMetadata`)
- **Integration** with `bavr-core` and `bavr-adapters`

## Architecture

```
application        ← your domain-specific logic
    ↓
bavr-agents        ← this package: semantic agents + outer orchestration
    ↓
bavr-adapters      ← external state ↔ BAVR representation
    ↓
bavr-core          ← inner BAVR recurrence (mathematics)
```

## Three Distinct Mechanisms

### 1. Inner BAVR recurrence (owned by `bavr`)

Continuous state propagation → deterministic evaluation → discrepancy → responsibility → correction → corrected state.

### 2. Outer semantic agent recurrence (owned by `bavr-agents`)

```
    Agent states at cycle t
            ↓
    BAVR evaluation (via bavr-adapters)
            ↓
        accepted?
         /      \
       yes       no
        │         ↓
        │    feedback / control
        │         ↓
        │   selective revision (scheduler)
        │         ↓
        │   explicit agent messages
        │         ↓
        └──────← updated agent states
```

### 3. Semantic agent communication (owned by `bavr-agents`)

Agent A → explicit `AgentMessage` → Agent B. This is NOT BAVR propagation.

## Agent Lifecycle

Agents follow explicit lifecycle states:

```
CREATED → READY → ACTIVE → WAITING → REVISE → ACTIVE → COMPLETED
                                            ↓
                                        FAILED → DISABLED → READY
```

Invalid transitions are rejected with `LifecycleError`.

## Agent State

```python
from bavr_agents import AgentIdentity, FunctionalAgent

agent = FunctionalAgent(
    identity=AgentIdentity(agent_id="researcher", name="Research Agent"),
    function=my_fn,
)
```

## Lifecycle Memory

Memory with explicit expiration and capacity policies:

```python
from bavr_agents import LifecycleMemory, ExpirationPolicy

memory = LifecycleMemory(
    capacity=100,
    policy=ExpirationPolicy.TTL,
)
memory.add("context", "important info", expires_cycle=5)
memory.set_cycle(6)  # expired item removed
```

## Communication Topology

```python
from bavr_agents import CommunicationTopology, TopologyType

topo = CommunicationTopology(
    topology_type=TopologyType.EXPLICIT_GRAPH,
    adjacency={"agent_a": {"agent_b": True}},
)
assert topo.can_communicate("agent_a", "agent_b") is True
assert topo.can_communicate("agent_b", "agent_a") is False
```

## Backend Capabilities

```python
from bavr_agents import BackendCapabilities

caps = BackendCapabilities(structured_output=True, tool_calling=True)
assert caps.supports("tool_calling")
caps.assert_supports("streaming")  # raises CapabilityError
```

## Tracing

```python
from bavr_agents import TraceRecorder, EventType

recorder = TraceRecorder()
recorder.emit(EventType.AGENT_STARTED, cycle=0, agent_id="a1")
recorder.emit(EventType.PROTOCOL_ACCEPTED, cycle=0)
print(recorder.to_json())  # JSON-serializable
```

## Configuration

```python
from bavr_agents import AgentSystemConfig

config = AgentSystemConfig.from_json('''
{
  "agents": [{"agent_id": "a1", "name": "Agent 1"}],
  "orchestration": {"max_agent_cycles": 5},
  "seed": 42
}
''')
```

## Reproducibility

```python
from bavr_agents import seed_everything, ExperimentMetadata

meta = seed_everything(42)
print(meta.pytorch_version, meta.cuda_available)
```

## Evaluation Metrics

```python
from bavr_agents import compute_metrics

metrics = compute_metrics(history, accepted=True)
print(metrics.to_dict())
```

## Custom BAVR Orchestration

```python
from bavr_agents import BAVROrchestrator

orchestrator = BAVROrchestrator(
    agents=[agent_a, agent_b],
    evaluator=bavr_evaluator,
    task="collaborative analysis",
    max_agent_cycles=5,
)
result = orchestrator.orchestrate()
```

The orchestrator:
1. Initializes all agents
2. Evaluates joint state through BAVR
3. If rejected: interprets feedback, selects agents for revision
4. Only selected agents re-execute; unselected agents' states are preserved
5. Repeats until BAVR acceptance or budget exhaustion

## Selective Revision

The default `FeedbackDrivenScheduler` uses BAVR feedback to determine which agents revise:

```python
from bavr_agents import FeedbackDrivenScheduler
scheduler = FeedbackDrivenScheduler()
```

Available schedulers:
- `FeedbackDrivenScheduler` — uses BAVR responsibility (default)
- `AllAgentsScheduler` — reruns all agents (baseline)
- `TopKResponsibilityScheduler` — top-K by responsibility

## Scientific Invariants

- **Invariant 1**: Deterministic acceptance cannot become rejection because of an agent update.
- **Invariant 2**: Unselected agents' results are preserved identically.
- **Invariant 3**: Inner BAVR recurrence and outer agent recurrence have separate budgets.
- **Invariant 4**: BAVR feedback is converted to explicit control without fabricating semantic meaning.

## Installation

```bash
pip install -e ../bavr          # bavr-core first
pip install -e ../bavr-adapters # then adapters
pip install -e .                # then this package
```

## Dependencies

- `torch` — core tensor operations
- `bavr-core` — mathematical BAVR recurrence
- `bavr-adapters` — representation translation

No external agent frameworks (LangChain, AutoGen, CrewAI, etc.) are required.
