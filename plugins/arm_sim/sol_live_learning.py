"""Collect live Sol decisions and distil an offline skill on the R1 simulator."""
import json
from uuid import uuid4
from pathlib import Path

import numpy as np

from cap_harness.model_client import ask
from r1_observer import ArmObserver, assessment, transfer_origins
from cap_harness.episode_cost import episode_cost
from r1_seven import GRIP, REV, TARGET, Simulation, scene, solve
from sol_transfer_training import (
    FINGER_COMMAND_MIN, FINGER_COMMAND_MAX, MODEL, grasp_rotation, yaw_schema, TEST, TRAIN, command_schema, execute, pack, teach,
)


class Unobserved(RuntimeError):
    pass


def observe(observer, source):
    readings = observer.read()
    track = readings["tracks"][source-1]
    return dict(tool_xyz=readings["tool_xyz"], object_xyz=track["position"],
                object_source=track["source"], age_s=track["age_s"],
                finger_positions=readings["finger_positions"])


def episode(model, source, target, previous_failure, log, memory):
    from arm_phase_memory import describe
    attempt = uuid4().hex
    from network_arm import local_devices
    plant = Simulation(model)
    try:
        env, observer = local_devices(plant)
    except BaseException:
        plant.close()
        raise
    actions = []
    peak = 0.0
    history = []
    try:
        positions = transfer_origins(observer,source,target)
        for phase in ("pick", "place"):
            before = observe(observer, source)
            if before["object_xyz"] is None:
                raise Unobserved("Target cube occluded in both cameras")
            prompt = ("Plan this phase of a simulated R1 transfer. Return 1 to 8 ordered commands. "
                      "move uses the phase XY and absolute table-frame height in metres; fingers "
                      "sets the slide position in metres. After pick the object must be lifted, "
                      "after place released and the tool retracted. Tool XYZ is the grasp centre. "
                      "Choose targets from the observed object and board positions, allowed ranges "
                      "and measured outcomes. Reuse earlier commands only where the evidence supports them. "
                      "Current parameters, phase, state, history, previous feedback: ")
            joint = env.model.joint("dex1_finger_joint_1")
            bounds = {"finger_travel_m": [max(FINGER_COMMAND_MIN, joint.range[0]), min(FINGER_COMMAND_MAX, joint.range[1])], "tool_height_m": [0., .15]}
            query = describe(phase, positions, before, history)
            hits = memory.recall(phase, query) if memory is not None else []
            fields = {"commands": {"type": "array", "minItems": 1, "maxItems": 8,
                                   "items": command_schema()},
                      "adopted": {"type": "array", "items": {"type": "string"}}}
            if phase == "pick":
                fields["grasp_yaw_deg"] = yaw_schema()
                prompt += " Select a table-frame jaw yaw for the square cube; consider alternate yaws after IK failure. "
            else:
                prompt += f" The grasp yaw stays at {yaw} degrees during placement. "
            reply = ask(prompt + json.dumps([positions, phase, before, bounds, history, previous_failure])
                        + " Retrieved evidence, including unsuccessful actions: " + json.dumps(hits)
                        + " Return adopted IDs only for cases you used, otherwise [].", fields, model=MODEL)
            if phase == "pick":
                yaw = reply["grasp_yaw_deg"]
                rotation = np.array(grasp_rotation(yaw))
            adopted = set(reply["adopted"])
            if not adopted.issubset({hit["id"] for hit in hits}):
                raise ValueError("Unrecognized experience ID")
            log.write(json.dumps(dict(scene=query, grasp_yaw_deg=yaw, recalled=[h["id"] for h in hits],
                                      adopted=sorted(adopted))) + "\n")
            events = []
            try:
                for cmd in reply["commands"]:
                    value = cmd["value"]
                    before = observe(observer, source)
                    event = dict(phase=phase, before=before, command=cmd)
                    try:
                        if cmd["op"] == "move" and 0 < value <= .15:
                            pos = [*positions[phase][:2], value]
                            q = solve(env, np.array(pos), rotation)
                            env.execute(TARGET, dict(enumerate(q)))
                            actions.append(["move", pos])
                        elif cmd["op"] == "fingers" and bounds["finger_travel_m"][0] <= value <= bounds["finger_travel_m"][1]:
                            env.execute(GRIP, {0: value})
                            actions.append(["fingers", value])
                        else:
                            raise ValueError(f"Invalid command: {cmd}")
                    finally:
                        event["after"] = observe(observer, source)
                        events.append(event)
                        log.write(json.dumps(event) + "\n")
                        log.flush()
                    history.append(event)
                    if event["after"]["object_source"] == "camera":
                        peak = max(peak, event["after"]["object_xyz"][2])
                last = events[-1]["after"]["object_xyz"]
                if events[-1]["after"]["object_source"] != "camera":
                    raise Unobserved("No final observation of the target cube")
                if phase == "pick" and last[2] <= .055:
                    raise RuntimeError(f"Lift height {last[2]*1000:.2f} mm, required >55 mm; shortfall {(0.055-last[2])*1000:.2f} mm")
                if phase == "place":
                    outcome = assessment(observer.read(), source, target, peak)
                    if outcome["verdict"] == "uncertain":
                        raise Unobserved("Final placement occluded")
                    if not outcome["success"]:
                        log.write(json.dumps({"placement_check": outcome}) + "\n")
                        log.flush()
                        raise RuntimeError("Failed postconditions: " + json.dumps(outcome["failed_checks"]))
            except Unobserved:
                raise
            except (RuntimeError, ValueError) as err:
                if memory is not None and events:
                    memory.review(phase, query, events, False, str(err),
                                  [h for h in hits if h["id"] in adopted], attempt)
                raise
            if memory is not None:
                memory.review(phase, query, events, True, "Phase postcondition verified",
                              [h for h in hits if h["id"] in adopted], attempt)
        return {"parameters": positions, "actions": actions, "grasp_yaw_deg": yaw}
    finally:
        observer.close()
        env.close()
        plant.close()


def train(out, memory_path, *, model=None, prior_review=None):
    from arm_phase_memory import PhaseMemory
    memory = PhaseMemory(memory_path) if memory_path is not None else None
    out.mkdir(parents=True, exist_ok=False)
    if model is None:
        model = scene(Path("outputs/r1-assets")/REV)
    demos = []
    for source, target in TRAIN:
        failure = prior_review
        for trial in range(1, 4):
            path = out / f"decisions-{source}-{target}-{trial}.jsonl"
            with path.open("w") as log:
                try:
                    with episode_cost(path.with_suffix(".cost.json")):
                        demo = episode(model, source, target, failure, log, memory)
                except (RuntimeError, ValueError) as err:
                    failure = {"error": str(err), "events": [
                        json.loads(line) for line in path.read_text().splitlines()]}
                    log.write(json.dumps({"failure": str(err)}) + "\n")
                    continue
            demos.append(demo)
            break
        else:
            return False
    (out/"demonstrations.json").write_text(json.dumps(demos, indent=2))
    review = prior_review
    for attempt in range(1, 4):
        with episode_cost(out/f"synthesis-{attempt}.cost.json"):
            policy = teach(demos, review)
        bundle = pack(policy, demos)
        development = [execute(model, bundle, *pair, audit_probability=1.0) for pair in TRAIN]
        review = {"proposal": policy, "development": development}
        (out/f"attempt-{attempt}.json").write_text(json.dumps(review, indent=2))
        if all(r["success"] for r in development):
            break
    else:
        return False
    (out/"candidate.json").write_text(json.dumps(bundle, indent=2))
    results = [execute(model, bundle, *pair, audit_probability=1.0) for pair in TEST]
    (out/"results.json").write_text(json.dumps(results, indent=2))
    print(json.dumps(results))
    if all(r["success"] for r in results):
        (out/"skills.json").write_text(json.dumps(bundle, indent=2))
        return True
    return False
