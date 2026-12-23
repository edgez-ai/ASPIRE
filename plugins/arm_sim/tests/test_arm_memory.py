from pathlib import Path

import pytest

pytest.importorskip("chromadb")


def test_gripper_closure_and_lift_are_distinct(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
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
