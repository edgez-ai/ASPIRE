"""Teach two reusable skills with Sol, then film a held-out ASPIRE simulation."""
import argparse
import json
from pathlib import Path

import numpy as np

from r1_observer import ArmObserver, assessment, transfer_origins
from cap_harness.execution_audit import ExecutionAudit
from cap_harness.episode_cost import episode_cost
from cap_harness.registry import ToolRegistry
from cap_harness.runtime import ProgramExecutor
from cap_harness.parameterized_skill import learn_steps
from r1_seven import GRIP, REV, TARGET, Simulation, placement_ok, save_video, scene, slot, solve
from r1_transfer_skill import extract, finger_step, waypoint_step

MODEL = "gpt-6.2-sol"
ROTATION = [[0, 0, 1], [0, 1, 0], [-1, 0, 0]]
TRAIN = [(3, 7), (1, 1)]
TEST = [(2, 5), (4, 2), (7, 4)]


def origin(region, index):
    return [*slot(region, index).tolist(), 0.0]


def command_schema():
    return {"type": "object", "additionalProperties": False,
               "properties": {"op": {"type": "string", "enum": ["move", "fingers"]},
                              "value": {"type": "number"}}, "required": ["op", "value"]}


def teach(demos, review=None):
    from direct import ask

    fields = {name: {"type": "array", "items": command_schema()} for name in ("pick", "place")}
    return ask("Infer two reusable ordered subskills from these successful R1 episodes. "
               "Each subskill takes its own table position. A move goes to its position's XY "
               "and value is absolute tool height in metres; fingers sets slide travel in metres. "
               "Use the observed values and order, including approach, lift and retreat. "
               "Return pick and place separately. Demonstrations: " + json.dumps(demos)
               + (" Revise the previous proposal using its development outcomes: " + json.dumps(review) if review else ""),
               fields, model=MODEL)


def execute(model, bundle, source, target, video=None, *, audit_probability=.25, audit_seed=None):
    audit = ExecutionAudit(audit_probability, audit_seed)
    env = Simulation(model)
    env.recording = video is not None
    observer = ArmObserver(env)
    peak = None
    try:
        reg = ToolRegistry(shared_public_names={"move_tool", "set_fingers", "pick", "place", "transfer"})

        # Predict the cube from the initial observation and commanded relative motion.
        # The transfer skill maintains a fixed wrist orientation.
        closed = False
        tool = None
        cube = None
        grasp_offset = None

        def compare(expected, observation):
            nonlocal peak
            point = observation["cubes_m"][source-1]
            measured = dict(tool=observation["tool_xyz"], cube=point,
                            fingers=observation["finger_positions"])
            errors = {}
            if expected["tool"] is not None:
                errors["tool_m"] = float(np.linalg.norm(np.subtract(measured["tool"], expected["tool"])))
            if point is not None:
                peak = max(peak or 0., point[2])
                errors["cube_m"] = float(np.linalg.norm(np.subtract(point, expected["cube"])))
            measured["errors"] = errors
            if any(error > .020 for error in errors.values()):
                return "deviation", measured
            if (min(measured["fingers"]) < -.002) != expected["closed"]:
                # Contact can constrain jaw travel during grasp or release at the table.
                if observation["tool_xyz"][2] < .035:
                    return "uncertain", measured
                return "deviation", measured
            return ("uncertain" if point is None else "matched"), measured

        def check():
            audit.after_action(dict(tool=tool, cube=cube, closed=closed), observer.read, compare)

        @reg.register(name="move_tool", layer="atomic", capability="motion", public=True)
        def move_tool(position, rotation):
            nonlocal tool, cube
            env.execute(TARGET, dict(enumerate(solve(env, np.array(position), np.array(rotation)))))
            tool = list(position)
            if grasp_offset is not None:
                cube = (np.array(tool)+grasp_offset).tolist()
            check()

        @reg.register(name="set_fingers", layer="atomic", capability="grip", public=True)
        def set_fingers(travel):
            nonlocal closed, grasp_offset
            env.execute(GRIP, {0: travel})
            closed = travel < -.002
            grasp_offset = np.subtract(cube,tool) if closed and tool is not None else None
            check()

        for name in ("pick", "place"):
            steps = []
            for item in bundle["skills"][name]:
                value = item["value"]
                if item["op"] == "move" and 0 < value <= .15:
                    steps.append(waypoint_step({"parameter": "origin", "offset": [0, 0, value]}, ROTATION))
                elif item["op"] == "fingers" and -.025 <= value <= .005:
                    steps.append(finger_step(value))
                else:
                    raise ValueError(f"Invalid command: {item}")
            reg.register_skill(name, ["origin"], steps)
        reg.register_skill("transfer", ["pick", "place"], bundle["transfer"])
        try:
            positions = transfer_origins(observer,source,target)
        except ValueError as err:
            result = assessment(observer.read(), source, target, None)
            return dict(source=source, target=target, **result, calls=[], error=str(err),
                        frames=0, observation_source="rgbd+encoders", chatgpt_cost={"calls":0,"estimated_usd":0.0})

        cube = observer.read()["cubes_m"][source-1]
        execution = ProgramExecutor(reg).execute_program(
            f"transfer({positions['pick']!r}, {positions['place']!r})")
        final = observer.read()
        result = assessment(final, source, target, peak)
        # Placement and a witnessed lift are separately auditable facts.
        expected = result["measurements"]["expected_m"]
        placed = None
        if all(x is not None for x in expected + final["cubes_m"]):
            placed = all(np.linalg.norm(np.subtract(p,q)) <= .008
                         for p,q in zip(final["cubes_m"],expected))
        lift_seen = peak is not None and peak > .055
        result.update(placement_verified=placed, lift_witnessed=lift_seen, audit=audit.report())
        if placed is False:
            result.update(success=False, verdict="negative")
        elif placed and not lift_seen and audit.probability < 1 and execution.ok:
            result.update(success=False, verdict="uncertain")
        if not execution.ok:
            result.update(success=False, verdict="negative")
        if video and env.frames:
            save_video(env.frames, video)
        return dict(chatgpt_cost={"calls":0,"estimated_usd":0.0}, source=source, target=target, **result, peak_m=peak, observation_source="rgbd+encoders",
                    frames=len(env.frames), calls=[c.tool for c in execution.calls],
                    error=None if execution.ok else execution.error.message)
    finally:
        observer.close()
        env.close()


def pack(policy, demos):
    composition = learn_steps([
        {"parameters": d["parameters"], "steps": [
            {"capability": name, "arguments": {"origin": d["parameters"][name]}}
            for name in ("pick", "place")]} for d in demos])
    return {"model": MODEL, "skills": policy, "transfer": composition}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    modes.add_parser("teach").add_argument("out", type=Path)
    live = modes.add_parser("learn-live")
    live.add_argument("out", type=Path)
    memories = live.add_mutually_exclusive_group()
    memories.add_argument("--no-memory", dest="memory", action="store_const", const=None, default=argparse.SUPPRESS)
    memories.add_argument("--memory", type=Path, default=Path("outputs/arm_sim/chroma"))
    run = modes.add_parser("run")
    run.add_argument("skill", type=Path)
    run.add_argument("--source", type=int, required=True, choices=range(1, 10))
    run.add_argument("--target", type=int, required=True, choices=range(1, 10))
    run.add_argument("--video", type=Path)
    run.add_argument("--audit-probability", type=float, default=.25)
    run.add_argument("--audit-seed", type=int)
    args = parser.parse_args()
    if args.mode == "teach":
        from sol_live_learning import train
        passed = train(args.out, None)
    elif args.mode == "learn-live":
        from sol_live_learning import train
        passed = train(args.out, args.memory)
    else:
        bundle = json.loads(args.skill.read_text())
        model = scene(Path("outputs/r1-assets")/REV)
        result = execute(model, bundle, args.source, args.target, args.video,
                         audit_probability=args.audit_probability, audit_seed=args.audit_seed)
        print(json.dumps(result))
        passed = result["success"]
    raise SystemExit(0 if passed else 1)
