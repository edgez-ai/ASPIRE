from pathlib import Path

import pytest


def test_track_requires_camera_anchor_and_expires(monkeypatch):
    pytest.importorskip("mujoco")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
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
