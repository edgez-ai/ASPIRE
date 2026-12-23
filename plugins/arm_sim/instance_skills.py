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


def base_offset(version):
    config = version / "base.json" if version else None
    return json.loads(config.read_text())["offset_xy_mm"] if config and config.exists() else [0., 0.]


def adapt(root, name, candidate, dimensions, yaw=None, offset=None):
    instance = SceneInstance(root, "r1", name)
    previous = instance.active()
    version = instance.begin("versions")
    if dimensions is None and previous is not None:
        dimensions = previous / "dimensions.json"
    calibration = load_dimensions(dimensions)
    yaw = camera_yaw(previous) if yaw is None else yaw
    offset = base_offset(previous) if offset is None else offset
    model = scene(Path("outputs/r1-assets") / REV, calibration, camera_yaw_deg=yaw, base_offset_mm=offset)
    save(version / "base.json", {"offset_xy_mm": offset})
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


def replay(root, name, source, target, rate, seed, video=None):
    instance = SceneInstance(root, "r1", name)
    version = instance.active()
    if version is None:
        raise ValueError(f"No validated skill for instance {name}")
    run = instance.begin("runs")
    save(run / "request.json", dict(version=version.name, source=source, target=target))
    model = scene(Path("outputs/r1-assets") / REV, version / "dimensions.json", camera_yaw_deg=camera_yaw(version),
                  base_offset_mm=base_offset(version))
    bundle = json.loads((version / "skills.json").read_text())
    result = execute(model, bundle, source, target, video=video, audit_probability=rate, audit_seed=seed)
    save(run / "result.json", result)
    print(json.dumps(dict(instance=name, version=version.name, evidence=str(run), verdict=result["verdict"])))
    return result["success"]
