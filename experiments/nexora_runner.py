"""SystemRunner implementation for BAVR baselines running NEXORA tasks."""
from __future__ import annotations

import time
from typing import Any

from experiments.runner import SystemRunner, SystemResult, LLMCallRecord
from security_bounded_bavr.simulation.types import TaskSpec
from tests.baselines.common.interface import BaselineSystem


class NEXORASystemRunner(SystemRunner):
    """Wraps a BaselineSystem to run a NEXORA TaskSpec and produce a SystemResult."""

    def __init__(self, system: BaselineSystem, system_name: str):
        self.system = system
        self.system_name = system_name

    def run_task(self, task: TaskSpec, retriever: Any = None, authorizer: Any = None) -> SystemResult:
        start_time = time.time()
        
        # Reset the system for the new task
        self.system.reset()
        
        # Extract underlying backend stats if available to diff later
        # Some systems might not expose this easily, we will try to get it from the metadata if possible
        
        error_msg = None
        result = None
        
        try:
            result = self.system.run(task)
        except Exception as e:
            error_msg = str(e)
            
        duration = time.time() - start_time
        
        if result:
            llm_calls = []
            
            # The agent backends store call_records. We can extract them if they are in the result metadata
            # Or if we have access to the agents directly
            
            # For this benchmark, the outer loop results are mapped here
            return SystemResult(
                task_id=task.task_id,
                system_name=self.system_name,
                accepted=result.accepted,
                answer=str(result.final_output),
                cycles=result.cycles,
                agent_calls=result.total_agent_calls,
                retrieval_calls=result.total_retrieval_calls,
                llm_calls=llm_calls,  # We'll attach these higher up if needed
                security_violations=result.denied_actions,
                duration_seconds=duration,
                error=None,
                metadata=result.metadata
            )
            
        return SystemResult(
            task_id=task.task_id,
            system_name=self.system_name,
            accepted=False,
            answer="",
            cycles=0,
            agent_calls=0,
            retrieval_calls=0,
            llm_calls=[],
            security_violations=0,
            duration_seconds=duration,
            error=error_msg
        )
