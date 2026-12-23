"""Run one arm placement in the four-sided study and record its offline replay."""
import argparse
import json
from pathlib import Path

from cap_harness.scene_instance import SceneInstance
from instance_skills import adapt, save, version_model
from sol_transfer_training import execute


def table_view_model(version):
    model = version_model(version)
    # MuJoCo cameras look down local -Z; identity keeps table +X right and +Y up.
    preview = model.camera("preview")
    preview.pos[:] = [0, -.27, 1.4]
    preview.quat[:] = [1, 0, 0, 0]
    return model


def main():
    directory = Path(__file__).parent
    layouts = json.loads((directory / "cardinal_layouts.json").read_text())
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("side", choices=layouts)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    side = args.side
    layout = layouts[side]
    candidate = directory / "samples/sampled-replay-ten/skills.json"
    store = args.out / "instances"
    instance = SceneInstance(store, "r1", side)
    if instance.path.exists():
        parser.error(f"Use a fresh output directory for this side: {instance.path}")
    passed = adapt(store, side, candidate, None, layout["camera_yaw_deg"],
                   layout["base_offset_mm"], layout["base_yaw_deg"])
    version, = (instance.path / "versions").iterdir()
    if passed:
        script = version / "skills.json"
        status = "validated"
    else:
        script = version / "training/candidate.json"
        status = "unvalidated training candidate"
        if not script.exists():
            script = candidate
            status = "original candidate"
    video = args.out / f"{side}.mp4"
    bundle = json.loads(script.read_text())
    result = execute(table_view_model(version), bundle, 2, 5, video=video, audit_probability=1.)
    save(args.out / f"{side}.json", dict(layout=layout, validated=passed, script=status, replay=result))
    print(side, status, result["verdict"], result["frames"], flush=True)


if __name__ == "__main__":
    main()
