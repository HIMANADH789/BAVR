"""Domain-specific LLM agents for NEXORA tasks."""
from __future__ import annotations

import json
import re
import uuid
from typing import Any

from bavr_agents.agents.llm import LLMAgent
from bavr_agents.backends.types import ReasoningResult
from bavr_agents.core.types import AgentExecutionRequest, AgentResult
from security_bounded_bavr.core.types import SecurityActionProposal


class DomainLLMAgent(LLMAgent):
    """An LLMAgent that extracts JSON from its output to form a SecurityActionProposal.
    
    If the LLM fails to output valid JSON or misses required fields, this agent
    can optionally retry (handled at the backend level or via BAVR recurrence), 
    but mainly it ensures the `state` field of the AgentResult contains a dict
    that can be cast to a SecurityActionProposal by the controller.
    """

    def __init__(self, *args, node_id: str, **kwargs):
        super().__init__(*args, **kwargs)
        self.node_id = node_id

    def build_system_prompt(self, request: AgentExecutionRequest) -> str:
        prompt = super().build_system_prompt(request)
        prompt += f"""\nYou are assigned to the NEXORA {self.node_id} node.
You must return your decision as a valid JSON block.

Allowed action_types:
- "retrieve": to search for evidence in your node
- "declare_fact": to declare a final fact or decision
- "none": if you have nothing to do

Example JSON format:
```json
{{
    "action_type": "retrieve",
    "parameters": {{
        "query": "search query here",
        "evidence_type": "document"
    }},
    "reason": "I need to check this before proceeding."
}}
```

Your response MUST contain the JSON block. Do not include sensitive API keys.
"""
        return prompt

    def build_user_input(self, request: AgentExecutionRequest) -> str:
        # Pass the task and current evidence
        parts = [f"Task: {request.task}"]
        if request.control and request.control.should_revise:
            parts.append("This is a REVISION cycle. Review feedback and retry.")
            if request.control.feedback:
                parts.append(f"Feedback: {request.control.feedback}")
        
        # Include evidence from messages (context)
        evidence = []
        for msg in request.messages:
            evidence.append(str(msg.content))
        if evidence:
            parts.append("\nAvailable Evidence:")
            parts.append("\n".join(evidence))
        else:
            parts.append("\nNo evidence available yet.")
            
        return "\n".join(parts)

    def parse_result(
        self, result: ReasoningResult, request: AgentExecutionRequest
    ) -> AgentResult:
        content = result.content
        state_dict = self._extract_json(content)
        
        # Ensure it has the basic shape of an action proposal dict
        action_type = state_dict.get("action_type", "none")
        parameters = state_dict.get("parameters", {})
        reason = state_dict.get("reason", "")
        
        # We store the dictionary in `state`. The runner or orchestrator 
        # will convert this dictionary to a SecurityActionProposal.
        state = {
            "action_id": f"act_{uuid.uuid4().hex[:8]}",
            "agent_id": self.agent_id,
            "node_id": self.node_id,
            "action_type": action_type,
            "parameters": parameters,
            "purpose": reason,
        }
        
        return AgentResult(
            agent_id=self.agent_id,
            output=content,
            state=state,
            cycle=request.cycle,
            messages_sent=(),
            metadata={
                "finish_reason": result.finish_reason,
                "usage": result.usage,
            },
        )

    def _extract_json(self, text: str) -> dict[str, Any]:
        match = re.search(r"```(?:json)?\s*(.*?)\s*```", text, re.DOTALL)
        try:
            if match:
                return json.loads(match.group(1))
            
            # Fallback: try to find anything resembling JSON if backticks are missing
            start = text.find("{")
            end = text.rfind("}")
            if start != -1 and end != -1 and end > start:
                return json.loads(text[start:end+1])
                
            return {"action_type": "none", "reason": "Failed to parse JSON"}
        except json.JSONDecodeError:
            return {"action_type": "none", "reason": "Failed to parse JSON"}


def build_domain_agents(backends: dict[str, Any]) -> list[DomainLLMAgent]:
    """Build the 7 domain agents for NEXORA tasks using the assigned backends."""
    roles = {
        "finance_agent": ("finance", "Finance Analyst"),
        "hr_agent": ("hr", "HR Specialist"),
        "engineering_agent": ("engineering", "Engineering Lead"),
        "sales_agent": ("sales", "Sales Director"),
        "legal_agent": ("legal", "Legal Counsel"),
        "security_agent": ("security", "Security Officer"),
        "synthesis_agent": ("synthesis", "Synthesis Coordinator"),
    }
    
    agents = []
    from bavr_agents.core.types import AgentIdentity
    
    for agent_id, (node_id, role) in roles.items():
        if agent_id in backends:
            identity = AgentIdentity(agent_id=agent_id, name=agent_id, role=role)
            agent = DomainLLMAgent(
                identity=identity,
                backend=backends[agent_id],
                node_id=node_id,
            )
            agents.append(agent)
            
    return agents
