from pathlib import Path

import pytest

pytest.importorskip("chromadb")
from cap_harness.structured_memory import StructuredMemory


def test_push_orientation_wraps_and_opposite_sides_do_not_match(tmp_path, monkeypatch):
    import math
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from pusht_structured_memory import describe

    phase, original = describe([10, 0, 0, 0, 0], 10, [], 10)
    same, rotated = describe([10, 0, 0, 0, 2*math.pi], 10, [], 10)
    opposite, other = describe([-10, 0, 0, 0, 0], 10, [], 10)
    memory = StructuredMemory(tmp_path, "push_test")
    memory.remember("case", phase, original, {"action": [1, 2]}, True, "old")
    assert memory.recall(same, rotated)[0]["distance"] < 1e-5
    assert not memory.recall(opposite, other)
