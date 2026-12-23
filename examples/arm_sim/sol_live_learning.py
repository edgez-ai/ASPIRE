"""Collect live Sol decisions and distil an offline skill on the R1 simulator."""
import json
from uuid import uuid4
from pathlib import Path

import numpy as np

from direct import ask
from r1_seven import GRIP, REV, TARGET, Simulation, placement_ok, scene, slot, solve
from sol_transfer_training import (
    MODEL, ROTATION, TEST, TRAIN, command_schema, execute, origin, pack, teach,
)


def observe(env, source):
    return {"tool_xyz": env.data.site("grasp_tcp").xpos.tolist(),
            "object_xyz": env.data.body(f"cube{source}").xpos.tolist(),
            "finger_positions": env.data.qpos[7:9].tolist()}


def episode(model, source, target, previous_failure, log, memory):
    from arm_phase_memory import describe
    attempt = uuid4().hex
    positions = {"pick": origin("source", source), "place": origin("target", target)}
    env = Simulation(model)
    actions = []
    peak = 0.0
    history = []
    try:
        for phase in ("pick", "place"):
            before = observe(env, source)
            prompt = ("Plan this phase of a simulated R1 transfer. Return 1 to 8 ordered commands. "
                      "move uses the phase XY and absolute table-frame height in metres; fingers "
                      "sets the slide position in metres. After pick the object must be lifted, "
                      "after place released and the tool retracted. Cubes are 24 mm tall on z=0. "
                      "Tool XYZ is the grasp centre. Use 0.015 m at contact, 0.09 m clearance. "
                      "Finger slide 0.002 m opens, -0.018 m grasps. "
                      "Current parameters, phase, state, current history and previous failed attempt: ")
            query = describe(phase, positions, before)
            hits = memory.recall(phase, query) if memory is not None else []
            fields = {"commands": {"type": "array", "minItems": 1, "maxItems": 8,
                                   "items": command_schema()},
                      "adopted": {"type": "array", "items": {"type": "string"}}}
            reply = ask(prompt + json.dumps([positions, phase, before, history, previous_failure])
                        + " Retrieved evidence, including unsuccessful actions: " + json.dumps(hits)
                        + " Return adopted IDs only for cases you used, otherwise [].", fields, model=MODEL)
            adopted = set(reply["adopted"])
            if not adopted.issubset({hit["id"] for hit in hits}):
                raise ValueError("Unrecognized experience ID")
            log.write(json.dumps(dict(scene=query, recalled=[h["id"] for h in hits],
                                      adopted=sorted(adopted))) + "\n")
            events = []
            try:
                for cmd in reply["commands"]:
                    value = cmd["value"]
                    before = observe(env, source)
                    event = dict(phase=phase, before=before, command=cmd)
                    try:
                        if cmd["op"] == "move" and 0 < value <= .15:
                            pos = [*positions[phase][:2], value]
                            q = solve(env, np.array(pos), np.array(ROTATION))
                            env.execute(TARGET, dict(enumerate(q)))
                            actions.append(["move", pos])
                        elif cmd["op"] == "fingers" and -.025 <= value <= .005:
                            env.execute(GRIP, {0: value})
                            actions.append(["fingers", value])
                        else:
                            raise ValueError(f"Invalid command: {cmd}")
                    finally:
                        event["after"] = observe(env, source)
                        events.append(event)
                        log.write(json.dumps(event) + "\n")
                        log.flush()
                    history.append(event)
                    peak = max(peak, event["after"]["object_xyz"][2])
                if phase == "pick" and env.data.body(f"cube{source}").xpos[2] <= .055:
                    raise RuntimeError("The object was not lifted by the pick phase")
                if phase == "place" and not (placement_ok(env, source, target) and peak > .055
                    and min(env.data.qpos[7:9]) > -.002 and env.data.site("grasp_tcp").xpos[2] > .055):
                    raise RuntimeError("Demonstration failed physical verification")
            except (RuntimeError, ValueError) as err:
                if memory is not None and events:
                    memory.review(phase, query, events, False, str(err),
                                  [h for h in hits if h["id"] in adopted], attempt)
                raise
            if memory is not None:
                memory.review(phase, query, events, True, "Phase postcondition verified",
                              [h for h in hits if h["id"] in adopted], attempt)
        return {"parameters": positions, "actions": actions}
    finally:
        env.close()


def train(out, memory_path):
    from arm_phase_memory import PhaseMemory
    memory = PhaseMemory(memory_path) if memory_path is not None else None
    out.mkdir(parents=True, exist_ok=False)
    model = scene(Path("outputs/r1-assets")/REV)
    demos = []
    for source, target in TRAIN:
        failure = None
        for trial in range(1, 4):
            path = out / f"decisions-{source}-{target}-{trial}.jsonl"
            with path.open("w") as log:
                try:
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
    review = None
    for attempt in range(1, 4):
        policy = teach(demos, review)
        bundle = pack(policy, demos)
        development = [execute(model, bundle, *pair) for pair in TRAIN]
        review = {"proposal": policy, "development": development}
        (out/f"attempt-{attempt}.json").write_text(json.dumps(review, indent=2))
        if all(r["success"] for r in development):
            break
    else:
        return False
    (out/"candidate.json").write_text(json.dumps(bundle, indent=2))
    results = [execute(model, bundle, *pair) for pair in TEST]
    (out/"results.json").write_text(json.dumps(results, indent=2))
    print(json.dumps(results))
    if all(r["success"] for r in results):
        (out/"skills.json").write_text(json.dumps(bundle, indent=2))
        return True
    return False
