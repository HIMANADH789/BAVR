"""B1: Hybrid RAG Baseline."""

from typing import Any
from tests.baselines.common.interface import BaselineSystem, BaselineResult
from bavr_agents.core.types import AgentExecutionRequest, AgentMessage
from experiments.runner import SystemRunner, SystemResult, LLMCallRecord
from security_bounded_bavr.simulation.types import TaskSpec


class HybridRAGSystem(BaselineSystem):
    """B1: Single-pass RAG using hybrid retrieval (lexical + dense).
    
    This is an iterative LLM-backed system, unlike the deterministic B0.
    It takes the synthesis agent and calls the HybridRetriever directly.
    """

    def __init__(self, system_kwargs: dict[str, Any]):
        self.system_kwargs = system_kwargs.copy()
        
        # We need the synthesis agent and the retriever
        self.synthesis_agent = self.system_kwargs.get("synthesis_agent")
        if not self.synthesis_agent:
            # Fallback to an agent registry lookup if passed
            registry = self.system_kwargs.get("agents")
            if registry:
                self.synthesis_agent = registry.get("synthesis_agent")
                
        if not self.synthesis_agent:
            raise ValueError("B1 requires a synthesis_agent in system_kwargs")
            
        # The retrieval backend (should be hybrid)
        retrieval_backends = self.system_kwargs.get("retrieval_backends", {})
        # Use hybrid if available, else whatever is at 'generic' or the first one
        self.retriever = retrieval_backends.get("hybrid")
        if not self.retriever and retrieval_backends:
            self.retriever = next(iter(retrieval_backends.values()))

    def run(self, query: Any, context: Any = None) -> BaselineResult:
        if isinstance(query, TaskSpec):
            task_id = query.task_id
            question = query.question
        else:
            task_id = "task_unknown"
            question = str(query)
            
        retrieval_calls = 0
        retrieved_texts = []
        
        # 1. Retrieve
        if self.retriever:
            retrieval_calls += 1
            # In a real RAG, we'd query all allowed nodes or just the general index
            allowed_nodes = None
            if isinstance(query, TaskSpec):
                allowed_nodes = set([agent.replace("_agent", "") for agent in query.allowed_agents])
                
            results = self.retriever.search(question, top_k=5, allowed_nodes=allowed_nodes)
            for res in results:
                # Mock a document text
                if hasattr(res, "text"):
                    text = res.text
                elif hasattr(res, "metadata") and "text" in res.metadata:
                    text = res.metadata["text"]
                else:
                    text = f"[{res.node_id}] Data from {res.source_type} (Score: {res.score:.2f})"
                retrieved_texts.append(text)
                
        # 2. Construct message
        messages = []
        if retrieved_texts:
            messages.append(AgentMessage(
                message_id="msg_rag_0",
                sender_id="system",
                content="Retrieved Documents:\n" + "\n---\n".join(retrieved_texts)
            ))
            
        # 3. Call synthesis agent
        request = AgentExecutionRequest(
            task=question,
            cycle=0,
            messages=tuple(messages),
            control=None
        )
        
        agent_result = self.synthesis_agent.act(request)
        
        # Determine acceptance and final output
        final_output = agent_result.output
        state = agent_result.state
        
        # If agent didn't declare_fact, force a final answer with a follow-up
        if not (isinstance(state, dict) and state.get("action_type") == "declare_fact"):
            followup_messages = list(messages) + [
                AgentMessage(
                    message_id="msg_rag_followup",
                    sender_id="system",
                    content="Based on the retrieved documents above, provide your final answer directly. Do NOT output a retrieve action. Output your answer as plain text."
                )
            ]
            followup_request = AgentExecutionRequest(
                task=question,
                cycle=1,
                messages=tuple(followup_messages),
                control=None
            )
            agent_result = self.synthesis_agent.act(followup_request)
            final_output = agent_result.output
            agent_calls_count = 2
        else:
            agent_calls_count = 1
        
        accepted = True  # Single-pass RAG always produces an answer
                
        # To match the metrics expected by BaselineResult
        metadata = {
            "task_id": task_id,
            "agent_id": self.synthesis_agent.agent_id,
        }
        if "usage" in agent_result.metadata:
            metadata["usage"] = agent_result.metadata["usage"]
            
        return BaselineResult(
            accepted=accepted,
            final_output=final_output,
            cycles=1,
            agent_invocations=agent_calls_count,
            retrieval_calls=retrieval_calls,
            denied_actions=0,
            promoted_count=len(retrieved_texts),
            exposure_consumed=0.0,
            communication_count=0,
            termination_reason="completed",
            initial_agent_calls=1,
            outer_revision_cycles=0,
            revision_agent_calls=0,
            total_agent_calls=agent_calls_count,
            total_retrieval_calls=retrieval_calls,
            revision_events=0,
            metadata=metadata
        )

    def reset(self) -> None:
        pass
