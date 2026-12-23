"""Teach two reusable skills with Sol, then film a held-out ASPIRE simulation."""
import argparse
import os
import json
from pathlib import Path

import numpy as np

from r1_observer import ArmObserver, assessment, transfer_origins
from cap_harness.execution_audit import ExecutionAudit, add_sampling_argument
from cap_harness.episode_cost import episode_cost
from cap_harness.registry import ToolRegistry
from cap_harness.runtime import ProgramExecutor
from cap_harness.parameterized_skill import learn_steps
from r1_seven import GRIP, REV, STATE, TARGET, Simulation, placement_ok, save_video, scene, slot, solve
from r1_transfer_skill import extract, finger_step, waypoint_step

MODEL = "gpt-6.2-sol"
FINGER_COMMAND_MIN, FINGER_COMMAND_MAX = -.025, .005
ROTATION = [[0, 0, 1], [0, 1, 0], [-1, 0, 0]]
TRAIN = [(3, 7), (1, 1)]
TEST = [(2, 5), (4, 2), (7, 4)]


def origin(region, index):
    return [*slot(region, index).tolist(), 0.0]


GRASP_YAWS = (0, 90, -90, 180)


def yaw_schema():
    return {"type": "integer", "enum": list(GRASP_YAWS)}


def grasp_rotation(yaw):
    """Rotate the parallel jaws about table Z, keeping the tool pointing down."""
    if type(yaw) not in (int, float) or yaw not in GRASP_YAWS:
        raise ValueError(f"Unsupported square-cube grasp yaw: {yaw}")
    c, s = np.cos(np.deg2rad(yaw)), np.sin(np.deg2rad(yaw))
    return (np.array([[c,-s,0], [s,c,0], [0,0,1]]) @ ROTATION).tolist()


def command_schema():
    return {"type": "object", "additionalProperties": False,
               "properties": {"op": {"type": "string", "enum": ["move", "fingers"]},
                              "value": {"type": "number"}}, "required": ["op", "value"]}


def teach(demos, review=None):
    from cap_harness.model_client import ask

    fields = {name: {"type": "array", "items": command_schema()} for name in ("pick", "place")}
    fields["grasp_yaw_deg"] = yaw_schema()
    return ask("Infer two reusable ordered subskills from these successful R1 episodes. "
               "Each subskill takes its own table position. A move goes to its position's XY "
               "and value is absolute tool height in metres; fingers sets slide travel in metres. "
               "Use the observed values and order, including approach, lift and retreat. "
               "Return pick and place separately and the demonstrated table-frame grasp_yaw_deg. Demonstrations: " + json.dumps(demos)
               + (" Revise the previous proposal using its development outcomes: " + json.dumps(review) if review else ""),
               fields, model=MODEL)


def audit_frame(rgb, sample):
    """Mark a completed observation on a recording-only RGB frame."""
    import cv2
    frame = rgb.copy()
    x = frame.shape[1] - 25
    y = 24
    cv2.rectangle(frame, (x-105, 5), (x+19, 43), (28, 30, 34), -1)
    cv2.putText(frame, f"CHECK {sample['step']}", (x-98, y+5),
                cv2.FONT_HERSHEY_SIMPLEX, .48, (245, 245, 245), 1, cv2.LINE_AA)
    verdict = sample["verdict"]
    if verdict == "matched":
        cv2.polylines(frame, [np.int32([(x-11,y), (x-4,y+7), (x+11,y-9)])],
                      False, (65, 225, 125), 4, cv2.LINE_AA)
    elif verdict == "deviation":
        for dy in (-9, 9):
            cv2.line(frame, (x-9,y-dy), (x+9,y+dy), (255, 75, 75), 4, cv2.LINE_AA)
    else:
        cv2.putText(frame, "?", (x-7,y+9), cv2.FONT_HERSHEY_SIMPLEX, .85,
                    (255, 200, 80), 2, cv2.LINE_AA)
    return frame


def execute(model, bundle, source, target, video=None, *, audit_probability=.25, audit_seed=None, devices=None, diagnose_hold=False):
    if diagnose_hold and devices is not None:
        raise ValueError("Hold diagnostics require the local simulator")
    rotation = grasp_rotation(bundle.get("grasp_yaw_deg", 0))
    audit = ExecutionAudit(audit_probability, audit_seed)
    if devices is None:
        from network_arm import local_devices
        plant = Simulation(model, dual_view_video=True)
        plant.recording = video is not None
        try:
            env, observer = local_devices(plant)
        except ValueError as err:
            if video:
                save_video([plant.recording_frame()] * 12, video)
            plant.close()
            return dict(source=source, target=target, success=False, verdict="uncertain",
                        placement_verified=None, lift_witnessed=False, error_mm=None, audit=audit.report(),
                        calls=[], frames=12 if video else 0, error=str(err),
                        chatgpt_cost={"calls":0, "estimated_usd":0.0})

    else:
        env, observer = devices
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
            nonlocal peak
            try:
                audit.after_action(dict(tool=tool, cube=cube, closed=closed), observer.read, compare)
            except RuntimeError:
                sample = audit.samples[-1] if audit.samples else None
                if diagnose_hold and sample and sample["step"] == audit.steps and sample["verdict"] == "deviation":
                    # Preserve the original stop. Advance physics with the same motor targets.
                    sample["encoders_at_stop"] = env.read(STATE)
                    peak_at_stop = peak
                    start = plant.data.time
                    readings = []
                    for delay in (.1, .3, 1.0):
                        while plant.data.time - start < delay:
                            plant.advance()
                        verdict, measured = compare(sample["expected"], observer.read())
                        readings.append(dict(elapsed_s=plant.data.time-start, verdict=verdict,
                                             measured=measured, encoders=env.read(STATE)))
                    peak = peak_at_stop
                    sample["hold_readings"] = readings
                raise
            finally:
                if video and audit.samples and audit.samples[-1]["step"] == audit.steps:
                    # Hold the post-action frame for 0.56 s, including a stop on deviation.
                    marked = audit_frame(plant.recording_frame(), audit.samples[-1])
                    plant.frames.extend([marked] * 7)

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
                    steps.append(waypoint_step({"parameter": "origin", "offset": [0, 0, value]}, rotation))
                elif item["op"] == "fingers" and FINGER_COMMAND_MIN <= value <= FINGER_COMMAND_MAX:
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
                        frames=0, observation_source="stereo_rgb+encoders", chatgpt_cost={"calls":0,"estimated_usd":0.0})

        initial = observer.read()
        cube = initial["cubes_m"][source-1]
        execution = ProgramExecutor(reg).execute_program(
            f"transfer({positions['pick']!r}, {positions['place']!r})")
        final = observer.read()
        result = assessment(final, source, target, peak, require_lift=False)
        # Placement and a witnessed lift are separately auditable facts.
        expected = result["measurements"]["expected_m"]
        placed = None
        if all(x is not None for x in expected + final["cubes_m"]):
            placed = all(np.linalg.norm(np.subtract(p,q)) <= .008
                         for p,q in zip(final["cubes_m"],expected))
        lift_seen = peak is not None and peak > .055
        result.update(placement_verified=placed, lift_witnessed=lift_seen, audit=audit.report())
        if not execution.ok:
            result.update(success=False, verdict="negative")
        if video and plant.frames:
            save_video(plant.frames, video)
        return dict(chatgpt_cost={"calls":0,"estimated_usd":0.0}, source=source, target=target, **result, peak_m=peak, observation_source="stereo_rgb+encoders",
                    initial_observation=initial, final_observation=final,
                    frames=len(plant.frames) if devices is None else 0, calls=[c.tool for c in execution.calls],
                    error=None if execution.ok else execution.error.message)
    finally:
        observer.close()
        env.close()
        if devices is None:
            plant.close()


def pack(policy, demos):
    composition = learn_steps([
        {"parameters": d["parameters"], "steps": [
            {"capability": name, "arguments": {"origin": d["parameters"][name]}}
            for name in ("pick", "place")]} for d in demos])
    return {"model": MODEL, "skills": {k: policy[k] for k in ("pick", "place")},
            "grasp_yaw_deg": policy.get("grasp_yaw_deg", 0), "transfer": composition}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    modes.add_parser("teach").add_argument("out", type=Path)
    live = modes.add_parser("learn-live")
    live.add_argument("out", type=Path)
    memories = live.add_mutually_exclusive_group()
    memories.add_argument("--no-memory", dest="memory", action="store_const", const=None, default=argparse.SUPPRESS)
    memories.add_argument("--memory", type=Path, default=Path(os.getenv("ASPIRE_MEMORY_DIR","outputs/arm_sim/chroma")))
    run = modes.add_parser("run")
    run.add_argument("skill", type=Path)
    run.add_argument("--source", type=int, required=True, choices=range(1, 10))
    run.add_argument("--target", type=int, required=True, choices=range(1, 10))
    run.add_argument("--video", type=Path)
    add_sampling_argument(run, default=.25)
    run.add_argument("--audit-seed", type=int)
    run.add_argument("--diagnose-hold", action="store_true", help="On deviation, log a stationary one-second simulation hold and stop")
    run.add_argument("--dimensions", type=Path, help="Local R1 kinematic calibration JSON")
    run.add_argument("--leshan-url", help="Leshan 1.x management server base URL")
    run.add_argument("--arm-endpoint", default="aspire-sim-arm")
    run.add_argument("--camera-endpoint", default="aspire-sim-camera")
    sim = modes.add_parser("simulate-client", help="Register simulated arm and camera with Leshan")
    sim.add_argument("--dimensions", type=Path)
    sim.add_argument("--server", default="coap://127.0.0.1:5683")
    sim.add_argument("--arm-endpoint", default="aspire-sim-arm")
    sim.add_argument("--camera-endpoint", default="aspire-sim-camera")
    adapt = modes.add_parser("adapt-instance", help="Validate or train a skill for a simulated installation")
    replay = modes.add_parser("replay-instance", help="Run the active skill of a simulated installation")
    for mode in (adapt, replay):
        mode.add_argument("instance")
        mode.add_argument("--store", type=Path, default=Path("outputs/instances"))
    adapt.add_argument("--candidate", type=Path)
    adapt.add_argument("--dimensions", type=Path)
    adapt.add_argument("--camera-yaw-deg", type=float)
    adapt.add_argument("--base-height-mm", type=float)
    adapt.add_argument("--base-tilt-deg", type=float)
    adapt.add_argument("--base-yaw-deg", type=float)
    adapt.add_argument("--base-offset-mm", nargs=2, type=float, metavar=("X", "Y"))
    replay.add_argument("--video", type=Path)
    replay.add_argument("--source", type=int, required=True, choices=range(1, 10))
    replay.add_argument("--target", type=int, required=True, choices=range(1, 10))
    add_sampling_argument(replay, default=.25)
    replay.add_argument("--audit-seed", type=int)
    args = parser.parse_args()
    if args.mode in ("adapt-instance", "replay-instance"):
        import instance_skills
        if args.mode == "adapt-instance":
            passed = instance_skills.adapt(args.store, args.instance, args.candidate, args.dimensions, args.camera_yaw_deg, args.base_offset_mm, args.base_yaw_deg, args.base_height_mm, args.base_tilt_deg)
        else:
            passed = instance_skills.replay(args.store, args.instance, args.source, args.target,
                                            args.observation_sample_rate, args.audit_seed, args.video)
        raise SystemExit(0 if passed else 1)
    if args.mode == "simulate-client":
        import asyncio
        from simulated_clients import serve
        asyncio.run(serve(args.server, args.arm_endpoint, args.camera_endpoint, args.dimensions))
        raise SystemExit(0)
    if args.mode == "teach":
        from sol_live_learning import train
        passed = train(args.out, None)
    elif args.mode == "learn-live":
        from sol_live_learning import train
        passed = train(args.out, args.memory)
    else:
        bundle = json.loads(args.skill.read_text())
        assets = Path("outputs/r1-assets") / REV
        devices = None
        if args.leshan_url:
            if args.video:
                parser.error("--video is only available for in-process simulation")
            from network_arm import RemoteArm, RemoteObserver
            arm = RemoteArm(assets, args.leshan_url, args.arm_endpoint, args.camera_endpoint, args.dimensions)
            devices = arm, RemoteObserver(arm)
            model = arm.model
        else:
            model = scene(assets, args.dimensions)
        result = execute(model, bundle, args.source, args.target, args.video,
                         audit_probability=args.observation_sample_rate, audit_seed=args.audit_seed, devices=devices, diagnose_hold=args.diagnose_hold)
        print(json.dumps(result))
        passed = result["success"]
    raise SystemExit(0 if passed else 1)
