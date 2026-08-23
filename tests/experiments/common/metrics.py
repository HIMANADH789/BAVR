"""Shared metric calculations — unified for baselines and SecurityBoundedBAVR."""
from __future__ import annotations
import statistics
from typing import Any


def compute_comparison_metrics(results: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute aggregate metrics from a list of run results.

    All systems (baselines + SecurityBoundedBAVR) must provide:
      - accepted
      - initial_agent_calls
      - outer_revision_cycles
      - revision_agent_calls
      - total_agent_calls
      - total_retrieval_calls (or retrieval_calls as fallback)
    """
    if not results:
        return {}

    n = len(results)
    accepted = sum(1 for r in results if r.get("accepted", False))

    def _get(key, fallback_key=None, default=0):
        """Get field with fallback."""
        for r in results:
            v = r.get(key)
            if v is not None:
                break
        vals = [r.get(key, r.get(fallback_key, default) if fallback_key else default) for r in results]
        return vals

    initial_calls = _get("initial_agent_calls")
    revision_cycles = _get("outer_revision_cycles")
    revision_calls = _get("revision_agent_calls")
    total_calls = _get("total_agent_calls")
    total_retrievals = _get("total_retrieval_calls", "retrieval_calls")
    denied = [r.get("denied_actions", 0) for r in results]
    exposure = [r.get("exposure_consumed", 0.0) for r in results]
    cycles = [r.get("cycles", 0) for r in results]

    first_pass_accepted = sum(
        1 for r in results
        if r.get("outer_revision_cycles", 0) == 0 and r.get("accepted", False)
    )

    return {
        "n": n,
        "success_rate": accepted / n,
        "acceptance_rate": accepted / n,
        "first_pass_acceptance_rate": first_pass_accepted / n if n > 0 else 0.0,
        "revision_rate": sum(1 for r in results if r.get("outer_revision_cycles", 0) > 0) / n if n > 0 else 0.0,
        # Backward-compatible
        "mean_cycles": statistics.mean(cycles),
        "median_cycles": statistics.median(cycles),
        "mean_agent_calls": statistics.mean(total_calls),
        "median_agent_calls": statistics.median(total_calls),
        "mean_retrieval_calls": statistics.mean(total_retrievals),
        "total_denied_actions": sum(denied),
        "mean_exposure": statistics.mean(exposure),
        "all_accepted": accepted == n,
        # Precise
        "mean_initial_agent_calls": statistics.mean(initial_calls),
        "mean_outer_revision_cycles": statistics.mean(revision_cycles),
        "median_outer_revision_cycles": statistics.median(revision_cycles),
        "mean_revision_agent_calls": statistics.mean(revision_calls),
        "mean_total_agent_calls": statistics.mean(total_calls),
        "mean_total_retrieval_calls": statistics.mean(total_retrievals),
    }
