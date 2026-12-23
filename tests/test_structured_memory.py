import pytest

pytest.importorskip("chromadb")
from cap_harness.structured_memory import StructuredMemory


def test_domains_phase_outcomes_and_idempotent_votes(tmp_path):
    def store(domain):
        return StructuredMemory(tmp_path, domain)

    first = store("adapter_one")
    second = store("adapter_two")
    first.remember("good", "move", [1., 0.], {"action": 4}, True, "old")
    first.remember("bad", "move", [1., 0.], {"action": 6}, False, "old")
    for _ in range(2):
        first.review("good", "trial", "supported")
        first.remember("good", "move", [1., 0.], {"action": 4}, True, "old")
    hits = first.recall("move", [1., 0.])
    assert [(h["id"], h["weight"]) for h in hits] == [("good", .6), ("bad", .5)]
    assert first.recall("move", [1., 0.], exclude_episode="old") == []
    assert first.recall("other", [1., 0.]) == []
    assert second.recall("move", [1., 0.]) == []

    assert first.recall("move", [10., 0.]) == []

def test_missing_values_are_distinct_from_observed_zero():
    from cap_harness.structured_memory import state_vector

    assert state_vector([None, 0.0]) != state_vector([0.0, None])
    with pytest.raises(ValueError):
        state_vector([float("nan")])

def test_host_plugin_memory_isolation(tmp_path, monkeypatch):
    monkeypatch.setenv("ASPIRE_MEMORY_DIR", str(tmp_path))
    monkeypatch.setenv("ASPIRE_PLUGIN_ID", "device-one")
    first = StructuredMemory.for_plugin()
    first.remember("case", "stage", [0.1], {"action": 2}, True, "episode")
    monkeypatch.setenv("ASPIRE_PLUGIN_ID", "device-two")
    second = StructuredMemory.for_plugin()
    assert first.collection.name != second.collection.name
    assert not second.recall("stage", [0.1])
    monkeypatch.setenv("ASPIRE_PLUGIN_ID", "device-one")
    assert StructuredMemory.for_plugin().recall("stage", [0.1])[0]["id"] == "case"
