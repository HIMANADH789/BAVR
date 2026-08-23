"""Error types for the bavr-agents package."""


class BAVRAgentsError(Exception):
    """Base error for bavr-agents."""


class AgentError(BAVRAgentsError):
    """An agent execution failed."""


class SchedulerError(BAVRAgentsError):
    """A scheduling decision failed."""


class IntegrationError(BAVRAgentsError):
    """Integration with bavr or bavr-adapters failed."""


class FinalizationError(BAVRAgentsError):
    """Finalization of orchestration results failed."""


class DeadlockError(BAVRAgentsError):
    """No revision candidates available and state was rejected."""
