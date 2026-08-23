"""Simple agents example — demonstrates FunctionalAgent without BAVR."""

from bavr_agents import (
    AgentExecutionRequest,
    AgentIdentity,
    FunctionalAgent,
)


def make_researcher(request: AgentExecutionRequest) -> dict:
    """A simple researcher agent function."""
    return {
        "output": f"Research findings for: {request.task}",
        "state": {"topic": request.task, "confidence": 0.7},
    }


def make_writer(request: AgentExecutionRequest) -> dict:
    """A simple writer agent function."""
    return {
        "output": f"Written draft for: {request.task}",
        "state": {"draft": True, "word_count": 150},
    }


def main():
    researcher = FunctionalAgent(
        identity=AgentIdentity(agent_id="researcher", name="Researcher", role="research"),
        function=make_researcher,
    )

    writer = FunctionalAgent(
        identity=AgentIdentity(agent_id="writer", name="Writer", role="writing"),
        function=make_writer,
    )

    task = "Write a report on BAVR architecture"

    # Run researcher
    req1 = AgentExecutionRequest(task=task, cycle=0)
    result1 = researcher.act(req1)
    print(f"[{result1.agent_id}] output: {result1.output}")
    print(f"[{result1.agent_id}] state:  {result1.state}")
    print()

    # Run writer
    req2 = AgentExecutionRequest(task=task, cycle=0)
    result2 = writer.act(req2)
    print(f"[{result2.agent_id}] output: {result2.output}")
    print(f"[{result2.agent_id}] state:  {result2.state}")
    print()

    # Run researcher again with revision control
    from bavr_agents import AgentControl

    control = AgentControl(
        agent_id="researcher",
        cycle=1,
        should_revise=True,
        feedback="Expand findings on correction transport",
    )
    req3 = AgentExecutionRequest(task=task, control=control, cycle=1)
    result3 = researcher.act(req3)
    print(f"[{result3.agent_id}] revision output: {result3.output}")
    print(f"[{result3.agent_id}] revision state:  {result3.state}")


if __name__ == "__main__":
    main()
