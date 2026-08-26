"""Determinism, metadata, local retrieval, and ground-truth isolation tests."""
from security_bounded_bavr.simulation.generator import GeneratorConfig, NexoraDataGenerator, NODES
from security_bounded_bavr.simulation.retrieval import HybridRetriever


def test_nexora_is_seed_deterministic_and_has_six_nodes():
    first, first_tasks = NexoraDataGenerator(GeneratorConfig(seed=7, number_of_records=2, number_of_documents=1, number_of_events=1)).generate()
    second, second_tasks = NexoraDataGenerator(GeneratorConfig(seed=7, number_of_records=2, number_of_documents=1, number_of_events=1)).generate()
    assert [(item.item_id, item.text, item.metadata) for item in first] == [(item.item_id, item.text, item.metadata) for item in second]
    assert {item.node_id for item in first} == set(NODES)
    assert len(first_tasks) == 30
    assert all(task.ground_truth is None for task in first_tasks)


def test_metadata_contains_security_lifecycle_fields():
    items, _ = NexoraDataGenerator(GeneratorConfig(number_of_records=1, number_of_documents=1)).generate()
    required = {"id", "node_id", "source_type", "created_at", "updated_at", "valid_from", "valid_until", "version", "classification", "authorization_scope", "provenance", "status", "supersedes", "superseded_by", "content_hash"}
    assert required <= set(items[0].metadata)


def test_duplicate_rate_creates_traceable_duplicates():
    items, _ = NexoraDataGenerator(GeneratorConfig(duplicate_rate=1.0, number_of_records=1, number_of_documents=0)).generate()
    assert any(item.metadata["duplicate_of"] for item in items)


def test_hybrid_retrieval_can_be_node_scoped():
    items, _ = NexoraDataGenerator(GeneratorConfig(number_of_records=2, number_of_documents=0)).generate()
    results = HybridRetriever(items).search("finance budget", allowed_nodes={"finance"})
    assert results
    assert all(result.node_id == "finance" for result in results)
