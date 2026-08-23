"""Terminal and markdown reporting."""
from __future__ import annotations
from typing import Any


def print_comparison_table(title: str, strategies: list[str], metrics: list[dict[str, Any]]) -> None:
    """Print a comparison table to terminal with precise metrics."""
    print(f"\n{'='*82}")
    print(f"  {title}")
    print(f"{'='*82}")
    header = (
        f"{'Strategy':<25} {'Success':>8} {'Init':>5} {'Rev':>5} "
        f"{'Total':>6} {'RevCyc':>7} {'Retr':>6}"
    )
    print(header)
    print("-" * 82)
    for strategy, m in zip(strategies, metrics):
        init_c = m.get("mean_initial_agent_calls", 0)
        rev_c = m.get("mean_revision_agent_calls", 0)
        tot_c = m.get("mean_total_agent_calls", 0)
        rev_cyc = m.get("mean_outer_revision_cycles", 0)
        retr = m.get("mean_total_retrieval_calls", m.get("mean_retrieval_calls", 0))
        row = (
            f"{strategy:<25} "
            f"{m.get('success_rate', 0):>7.1%} "
            f"{init_c:>4.0f} "
            f"{rev_c:>4.0f} "
            f"{tot_c:>5.0f} "
            f"{rev_cyc:>6.1f} "
            f"{retr:>5.0f}"
        )
        print(row)
    print("-" * 82)
    print(f"  Legend: Init=InitialCalls  Rev=RevisionCalls  Total=TotalAgentCalls")
    print(f"          RevCyc=OuterRevisionCycles  Retr=TotalRetrievals")


def generate_markdown_summary(title: str, strategies: list[str], metrics: list[dict[str, Any]]) -> str:
    """Generate a markdown summary."""
    lines = [f"# {title}\n"]
    lines.append("| Strategy | Success | Init Calls | Rev Calls | Total Calls | Rev Cycles | Retrievals |")
    lines.append("|----------|:-------:|:----------:|:---------:|:-----------:|:----------:|:----------:|")
    for strategy, m in zip(strategies, metrics):
        lines.append(
            f"| {strategy} | {m.get('success_rate', 0):.1%} | "
            f"{m.get('mean_initial_agent_calls', 0):.0f} | "
            f"{m.get('mean_revision_agent_calls', 0):.0f} | "
            f"{m.get('mean_total_agent_calls', 0):.0f} | "
            f"{m.get('mean_outer_revision_cycles', 0):.1f} | "
            f"{m.get('mean_total_retrieval_calls', m.get('mean_retrieval_calls', 0)):.0f} |"
        )
    return "\n".join(lines)
