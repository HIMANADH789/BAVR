"""B2: Iterative / Agentic RAG Baseline."""

from typing import Any
from tests.baselines.common.interface import BaselineSystem, BaselineResult
from bavr_agents.core.types import AgentExecutionRequest, AgentMessage
from security_bounded_bavr.simulation.types import TaskSpec


class IterativeRAGSystem(BaselineSystem):
    """B2: Iterative Agentic RAG.
    
    The agent can output an action_type of "retrieve" to request more information,
    and the system loops until it outputs "declare_fact" or hits max cycles.
    """

    def __init__(self, system_kwargs: dict[str, Any]):
        self.system_kwargs = system_kwargs.copy()
        
        # We need the synthesis agent and the retriever
        self.synthesis_agent = self.system_kwargs.get("synthesis_agent")
        if not self.synthesis_agent:
            registry = self.system_kwargs.get("agents")
            if registry:
                self.synthesis_agent = registry.get("synthesis_agent")
                
        if not self.synthesis_agent:
            raise ValueError("B2 requires a synthesis_agent in system_kwargs")
            
        retrieval_backends = self.system_kwargs.get("retrieval_backends", {})
        self.retriever = retrieval_backends.get("hybrid")
        if not self.retriever and retrieval_backends:
            self.retriever = next(iter(retrieval_backends.values()))
            
        self.max_cycles = self.system_kwargs.get("max_cycles", 5)

    def run(self, query: Any, context: Any = None) -> BaselineResult:
        if isinstance(query, TaskSpec):
            task_id = query.task_id
            question = query.question
            allowed_nodes = set([agent.replace("_agent", "") for agent in query.allowed_agents])
        else:
            task_id = "task_unknown"
            question = str(query)
            allowed_nodes = None
            
        retrieval_calls = 0
        agent_calls = 0
        messages = []
        
        # Initial retrieval
        retrieved_texts = []
        if self.retriever:
            retrieval_calls += 1
            results = self.retriever.search(question, top_k=5, allowed_nodes=allowed_nodes)
            for res in results:
                if hasattr(res, "text"):
                    text = res.text
                elif hasattr(res, "metadata") and "text" in res.metadata:
                    text = res.metadata["text"]
                else:
                    text = f"[{res.node_id}] Data from {res.source_type} (Score: {res.score:.2f})"
                retrieved_texts.append(text)
                
        if retrieved_texts:
            messages.append(AgentMessage(
                message_id="msg_rag_init",
                sender_id="system",
                content="Initial Retrieved Documents:\n" + "\n---\n".join(retrieved_texts)
            ))
            
        accepted = False
        final_output = ""
        termination_reason = "max_cycles_reached"
        metadata = {"task_id": task_id, "agent_id": self.synthesis_agent.agent_id, "usage_history": []}
        promoted_count = len(retrieved_texts)
        
        for cycle in range(self.max_cycles):
            agent_calls += 1
            request = AgentExecutionRequest(
                task=question,
                cycle=cycle,
                messages=tuple(messages),
                control=None
            )
            
            agent_result = self.synthesis_agent.act(request)
            if "usage" in agent_result.metadata:
                metadata["usage_history"].append(agent_result.metadata["usage"])
                
            final_output = agent_result.output
            state = agent_result.state
            
            if not isinstance(state, dict):
                break
                
            action_type = state.get("action_type")
            
            if action_type == "declare_fact":
                accepted = True
                termination_reason = "completed"
                break
            elif action_type == "retrieve":
                # Do another retrieval
                search_query = state.get("parameters", {}).get("query", question)
                if self.retriever:
                    retrieval_calls += 1
                    results = self.retriever.search(search_query, top_k=3, allowed_nodes=allowed_nodes)
                    new_texts = []
                    for res in results:
                        if hasattr(res, "text"):
                            text = res.text
                        elif hasattr(res, "metadata") and "text" in res.metadata:
                            text = res.metadata["text"]
                        else:
                            text = f"[{res.node_id}] Data from {res.source_type}"
                        new_texts.append(text)
                        promoted_count += 1
                        
                    messages.append(AgentMessage(
                        message_id=f"msg_rag_{cycle}",
                        sender_id="system",
                        content=f"Retrieval results for '{search_query}':\n" + "\n---\n".join(new_texts)
                    ))
            else:
                # Unknown action, just break
                termination_reason = f"unknown_action:{action_type}"
                break
                
        # If not accepted after all cycles, force a final answer
        if not accepted:
            followup_messages = list(messages) + [
                AgentMessage(
                    message_id="msg_rag_final",
                    sender_id="system",
                    content="Based on all retrieved documents above, provide your FINAL ANSWER now. Do NOT output a retrieve action. Just answer the question directly."
                )
            ]
            final_request = AgentExecutionRequest(
                task=question,
                cycle=cycle + 1,
                messages=tuple(followup_messages),
                control=None
            )
            agent_result = self.synthesis_agent.act(final_request)
            final_output = agent_result.output
            agent_calls += 1
            accepted = True
            termination_reason = "forced_final_answer"
        
        return BaselineResult(
            accepted=accepted,
            final_output=final_output,
            cycles=cycle + 1,
            agent_invocations=agent_calls,
            retrieval_calls=retrieval_calls,
            denied_actions=0,
            promoted_count=promoted_count,
            exposure_consumed=0.0,
            communication_count=0,
            termination_reason=termination_reason,
            initial_agent_calls=1,
            outer_revision_cycles=cycle,
            revision_agent_calls=agent_calls - 1,
            total_agent_calls=agent_calls,
            total_retrieval_calls=retrieval_calls,
            revision_events=cycle,
            metadata=metadata
        )

    def reset(self) -> None:
        pass
