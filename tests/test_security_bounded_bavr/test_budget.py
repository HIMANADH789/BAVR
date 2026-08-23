"""Tests for exposure budget."""
from security_bounded_bavr.security.budget import ExposureBudget


class TestExposureBudget:
    def test_can_afford(self):
        budget = ExposureBudget(total_budget=10.0, remaining_budget=10.0)
        assert budget.can_afford(5.0)
        assert budget.can_afford(10.0)

    def test_cannot_afford(self):
        budget = ExposureBudget(total_budget=10.0, remaining_budget=2.0)
        assert not budget.can_afford(5.0)

    def test_deduct(self):
        budget = ExposureBudget(total_budget=10.0, remaining_budget=10.0)
        budget.deduct(3.0)
        assert budget.remaining_budget == 7.0
        assert len(budget.consumed_log) == 1

    def test_exhausted(self):
        budget = ExposureBudget(total_budget=5.0, remaining_budget=0.0)
        assert budget.is_exhausted
        assert not budget.can_afford(1.0)

    def test_per_node_budget(self):
        budget = ExposureBudget(
            total_budget=100.0,
            per_node_budget={"n1": 5.0, "n2": 10.0},
        )
        assert budget.can_afford(3.0, node_id="n1")
        assert not budget.can_afford(8.0, node_id="n1")
        assert budget.can_afford(8.0, node_id="n2")

    def test_negative_cost_rejected(self):
        budget = ExposureBudget(total_budget=100.0, remaining_budget=100.0)
        assert not budget.can_afford(-1.0)

    def test_per_node_deduct(self):
        budget = ExposureBudget(
            total_budget=100.0,
            per_node_budget={"n1": 10.0},
        )
        budget.deduct(3.0, node_id="n1")
        assert budget.per_node_remaining["n1"] == 7.0
