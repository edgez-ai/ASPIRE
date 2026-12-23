"""Adapt a skill against observations from this simulated installation."""
import json
from pathlib import Path

from cap_harness.scene_instance import SceneInstance
from r1_dimensions import load_dimensions
from r1_seven import REV, scene
from sol_transfer_training import TRAIN, TEST, execute


def save(path, data):
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def camera_yaw(version):
    config = version / "camera.json" if version else None
    return json.loads(config.read_text())["yaw_deg"] if config and config.exists() else 0.


def base_pose(version):
    config = version / "base.json" if version else None
    return json.loads(config.read_text()) if config and config.exists() else {}


def adapt(root, name, candidate, dimensions, yaw=None, offset=None, base_yaw=None, height=None, tilt=None):
    instance = SceneInstance(root, "r1", name)
    previous = instance.active()
    version = instance.begin("versions")
    if dimensions is None and previous is not None:
        dimensions = previous / "dimensions.json"
    calibration = load_dimensions(dimensions)
    yaw = camera_yaw(previous) if yaw is None else yaw
    prior_pose = base_pose(previous)
    offset = prior_pose.get("offset_xy_mm", [0., 0.]) if offset is None else offset
    base_yaw = prior_pose.get("yaw_deg", 0.) if base_yaw is None else base_yaw
    height = prior_pose.get("height_mm", 0.) if height is None else height
    tilt = prior_pose.get("tilt_deg", 0.) if tilt is None else tilt
    model = scene(Path("outputs/r1-assets") / REV, calibration, camera_yaw_deg=yaw, base_offset_mm=offset, base_yaw_deg=base_yaw,
                  base_height_mm=height, base_tilt_deg=tilt)
    save(version / "base.json", {"offset_xy_mm": offset, "yaw_deg": base_yaw, "height_mm": height, "tilt_deg": tilt})
    save(version / "camera.json", {"yaw_deg": yaw})
    save(version / "dimensions.json", calibration)
    origin = candidate or (previous / "skills.json" if previous else None)
    context = None
    if origin is not None:
        bundle = json.loads(origin.read_text())
        development = [execute(model, bundle, *pair, audit_probability=1) for pair in TRAIN]
        save(version / "fit.json", dict(source=str(origin), development=development))
        if all(r["success"] for r in development):
            validation = [execute(model, bundle, *pair, audit_probability=1) for pair in TEST]
            save(version / "validation.json", validation)
            if all(r["success"] for r in validation):
                save(version / "skills.json", bundle)
                instance.promote(version)
                print(f"{name}: verified existing skill, version {version.name}")
                return True
        context = dict(proposal=bundle["skills"], development=development)
    from sol_live_learning import train
    trained = version / "training"
    if not train(trained, instance.path / "chroma", model=model, prior_review=context):
        print(f"{name}: adaptation failed, evidence in {version}")
        return False
    save(version / "skills.json", json.loads((trained / "skills.json").read_text()))
    instance.promote(version)
    print(f"{name}: activated newly trained skill {version.name}")
    return True


def version_model(version):
    pose = base_pose(version)
    return scene(Path("outputs/r1-assets") / REV, version / "dimensions.json",
                 camera_yaw_deg=camera_yaw(version), base_offset_mm=pose.get("offset_xy_mm", [0., 0.]),
                 base_yaw_deg=pose.get("yaw_deg", 0.), base_height_mm=pose.get("height_mm", 0.),
                 base_tilt_deg=pose.get("tilt_deg", 0.))


def replay(root, name, source, target, rate, seed, video=None):
    instance = SceneInstance(root, "r1", name)
    version = instance.active()
    if version is None:
        raise ValueError(f"No validated skill for instance {name}")
    run = instance.begin("runs")
    save(run / "request.json", dict(version=version.name, source=source, target=target))
    model = version_model(version)
    bundle = json.loads((version / "skills.json").read_text())
    result = execute(model, bundle, source, target, video=video, audit_probability=rate, audit_seed=seed)
    save(run / "result.json", result)
    print(json.dumps(dict(instance=name, version=version.name, evidence=str(run), verdict=result["verdict"])))
    return result["success"]
