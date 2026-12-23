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

def test_gripper_closure_and_lift_are_distinct(tmp_path, monkeypatch):
    from pathlib import Path
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]/"examples/arm_sim"))
    from arm_phase_memory import PhaseMemory, describe

    arm = PhaseMemory(tmp_path)
    positions = {"pick": [0., 0., 0.]}
    state = {"tool_xyz": [0., 0., .1], "object_xyz": [0., 0., .07],
             "finger_positions": [-.01, -.01]}
    lifted = describe("pick", positions, state)
    arm.review("pick", lifted, [{"command": "lift", "after": state}], True, "lift measured", [], "a")
    closed_only = describe("pick", positions, dict(state, object_xyz=[0., 0., .012]))
    assert arm.recall("pick", lifted)
    assert not arm.recall("pick", closed_only)


def test_push_orientation_wraps_and_opposite_sides_do_not_match(tmp_path, monkeypatch):
    import math
    from pathlib import Path
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]/"examples/pusht"))
    from pusht_structured_memory import describe

    phase, original = describe([10, 0, 0, 0, 0], 10, [], 10)
    same, rotated = describe([10, 0, 0, 0, 2*math.pi], 10, [], 10)
    opposite, other = describe([-10, 0, 0, 0, 0], 10, [], 10)
    memory = StructuredMemory(tmp_path, "push_test")
    memory.remember("case", phase, original, {"action": [1, 2]}, True, "old")
    assert memory.recall(same, rotated)[0]["distance"] < 1e-5
    assert not memory.recall(opposite, other)
