import json
from pathlib import Path

import pytest

from cap_harness.episode_cost import episode_cost, record


def test_usage_includes_cached_input_and_incomplete_responses(tmp_path):
    p = tmp_path/"cost.json"
    with episode_cost(p):
        record("gpt-6.2-sol", {"usage":{"input_tokens":100, "output_tokens":30,
                                        "input_tokens_details":{"cached_tokens":20}}})
    assert json.loads(p.read_text())["estimated_usd"] == pytest.approx((80*2+20*.1+30*10)/1e6)
    with episode_cost(p):
        record("gpt-6.2-sol")
    assert json.loads(p.read_text())["estimated_usd"] is None


def test_track_requires_camera_anchor_and_expires(monkeypatch):
    pytest.importorskip("mujoco")
    root = Path(__file__).resolve().parents[1]
    monkeypatch.syspath_prepend(str(root/"examples/arm_sim"))
    from r1_observer import ObjectTracks
    tracks = ObjectTracks()
    closed = [-.01, -.01]
    assert tracks.update(0,[0,0,.03],closed,[None])[0]["source"] == "unknown"
    tracks.update(.1,[0,0,.03],closed,[[0,0,.02]])
    predicted = tracks.update(.5,[0,0,.09],closed,[None])[0]
    assert predicted["source"] == "gripper_translation_estimate"
    assert predicted["position"] == pytest.approx([0,0,.08])
    assert tracks.update(3,[0,0,.09],closed,[None])[0]["source"] == "unknown"
    assert tracks.update(4,[0,0,.09],closed,[[.02,0,.06]])[0]["position"] == [.02,0,.06]
    assert tracks.update(4.1,[0,0,.09],[0,0],[None])[0]["source"] == "unknown"
