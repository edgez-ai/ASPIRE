"""Run one shifted placement at the upper or lower station and record its offline replay."""
import argparse
import json
import math
from pathlib import Path

from cap_harness.scene_instance import SceneInstance
from instance_skills import adapt, save, version_model
from sol_transfer_training import execute


def shifted_layout(layout, forward, right):
    limit = layout["travel_limit_mm"]
    if not all(math.isfinite(v) and abs(v) <= limit for v in (forward, right)):
        raise ValueError(f"Offsets along either station axis must be within +/-{limit} mm")
    # At zero yaw the base faces table -Y, with the station's right along -X.
    angle = math.radians(layout["base_yaw_deg"])
    c, s = round(math.cos(angle), 15), round(math.sin(angle), 15)
    x, y = layout["base_offset_mm"]
    return dict(layout, base_offset_mm=[x + s*forward - c*right, y - c*forward - s*right],
                forward_mm=forward, right_mm=right)


def main():
    directory = Path(__file__).parent
    layouts = json.loads((directory / "cardinal_layouts.json").read_text())
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("side", choices=layouts)
    parser.add_argument("out", type=Path)
    parser.add_argument("--forward-mm", type=float, default=0.)
    parser.add_argument("--right-mm", type=float, default=0.)
    args = parser.parse_args()
    side = args.side
    try:
        layout = shifted_layout(layouts[side], args.forward_mm, args.right_mm)
    except ValueError as err:
        parser.error(str(err))
    if args.forward_mm or args.right_mm:
        side += f"-f{args.forward_mm}-r{args.right_mm}".replace(".", "p").replace("+", "")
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
    result = execute(version_model(version), bundle, 2, 5, video=video, audit_probability=1.)
    save(args.out / f"{side}.json", dict(layout=layout, validated=passed, script=status, replay=result))
    print(side, status, result["verdict"], result["frames"], flush=True)


if __name__ == "__main__":
    main()
