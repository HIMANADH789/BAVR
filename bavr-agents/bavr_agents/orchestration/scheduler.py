"""Revision schedulers — decide which agents should revise."""

from __future__ import annotations

import abc
from typing import Any, Mapping, Sequence

from bavr_agents.agents.base import Agent
from bavr_agents.core.types import AgentControl, AgentResult, RevisionDecision


class RevisionScheduler(abc.ABC):
    """Decides which agents should revise after a rejected evaluation."""

    @abc.abstractmethod
    def select_agents(
        self,
        state: Mapping[str, AgentResult],
        feedback: Any,
        controls: Mapping[str, AgentControl],
        agents: Sequence[Agent],
    ) -> RevisionDecision:
        """Select agents for revision."""
        ...


class FeedbackDrivenScheduler(RevisionScheduler):
    """Default scheduler: uses BAVR-derived feedback to select agents.

    Selects agents whose control has should_revise=True.
    """

    def select_agents(
        self,
        state: Mapping[str, AgentResult],
        feedback: Any,
        controls: Mapping[str, AgentControl],
        agents: Sequence[Agent],
    ) -> RevisionDecision:
        selected: list[str] = []
        priorities: dict[str, float] = {}
        reasons: dict[str, str] = {}

        for agent_id, control in controls.items():
            if control.should_revise:
                selected.append(agent_id)
                if control.priority is not None:
                    priorities[agent_id] = control.priority
                if control.responsibility is not None:
                    reasons[agent_id] = f"responsibility={control.responsibility:.4f}"
                else:
                    reasons[agent_id] = "BAVR rejected, should_revise=True"

        return RevisionDecision(
            selected_agent_ids=tuple(selected),
            priorities=priorities,
            reasons=reasons,
        )


class AllAgentsScheduler(RevisionScheduler):
    """Baseline: all agents revise every time."""

    def select_agents(
        self,
        state: Mapping[str, AgentResult],
        feedback: Any,
        controls: Mapping[str, AgentControl],
        agents: Sequence[Agent],
    ) -> RevisionDecision:
        all_ids = [a.agent_id for a in agents]
        return RevisionDecision(
            selected_agent_ids=tuple(all_ids),
            reasons={aid: "all-agents baseline" for aid in all_ids},
        )


class TopKResponsibilityScheduler(RevisionScheduler):
    """Select top-k agents by responsibility score."""

    def __init__(self, k: int = 1) -> None:
        self._k = k

    def select_agents(
        self,
        state: Mapping[str, AgentResult],
        feedback: Any,
        controls: Mapping[str, AgentControl],
        agents: Sequence[Agent],
    ) -> RevisionDecision:
        # Sort by responsibility (highest first)
        scored: list[tuple[str, float]] = []
        for agent_id, control in controls.items():
            resp = control.responsibility if control.responsibility is not None else 0.0
            scored.append((agent_id, resp))

        scored.sort(key=lambda x: x[1], reverse=True)
        selected_ids = [aid for aid, _ in scored[: self._k]]

        return RevisionDecision(
            selected_agent_ids=tuple(selected_ids),
            reasons={aid: "top-k responsibility" for aid in selected_ids},
        )
