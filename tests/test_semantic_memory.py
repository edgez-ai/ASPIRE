import pytest

pytest.importorskip("chromadb")
from cap_harness.semantic_memory import SemanticMemory


def test_domains_phase_outcomes_and_idempotent_votes(tmp_path):
    def store(domain):
        return SemanticMemory(tmp_path, domain, encode=lambda text: [1., 0.])

    first = store("adapter_one")
    second = store("adapter_two")
    first.remember("good", "move", "before", {"action": 4}, True, "old")
    first.remember("bad", "move", "before", {"action": 6}, False, "old")
    for _ in range(2):
        first.review("good", "trial", "supported")
        first.remember("good", "move", "before", {"action": 4}, True, "old")
    hits = first.recall("move", "before")
    assert [(h["id"], h["weight"]) for h in hits] == [("good", .6), ("bad", .5)]
    assert first.recall("move", "before", exclude_episode="old") == []
    assert first.recall("other", "before") == []
    assert second.recall("move", "before") == []
