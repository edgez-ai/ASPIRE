"""Teach two reusable skills with Sol, then film a held-out ASPIRE simulation."""
import argparse
import json
from pathlib import Path

import numpy as np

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


def demonstration(model, source, target):
    skill = extract(model, source, target)
    anchors = {"pick": origin("source", source), "place": origin("target", target)}
    actions = []
    for step in skill["steps"]:
        args = step["arguments"]
        if "travel" in args:
            actions.append(["fingers", args["travel"]["literal"]])
        else:
            binding = args["position"]
            xyz = np.add(anchors[binding["parameter"]], binding["offset"])
            actions.append(["move", xyz.round(3).tolist()])
    return {"parameters": anchors, "actions": actions}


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


def execute(model, bundle, source, target, video=None):
    env = Simulation(model)
    env.recording = video is not None
    peak = 0.0
    try:
        reg = ToolRegistry(shared_public_names={"move_tool", "set_fingers", "pick", "place", "transfer"})

        @reg.register(name="move_tool", layer="atomic", capability="motion", public=True)
        def move_tool(position, rotation):
            nonlocal peak
            env.execute(TARGET, dict(enumerate(solve(env, np.array(position), np.array(rotation)))))
            peak = max(peak, float(env.data.body(f"cube{source}").xpos[2]))

        @reg.register(name="set_fingers", layer="atomic", capability="grip", public=True)
        def set_fingers(travel):
            env.execute(GRIP, {0: travel})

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
        execution = ProgramExecutor(reg).execute_program(
            f"transfer({origin('source', source)!r}, {origin('target', target)!r})")
        passed = bool(execution.ok and peak > .055 and min(env.data.qpos[7:9]) > -.002
                      and env.data.site("grasp_tcp").xpos[2] > .055 and placement_ok(env, source, target))
        if video and env.frames:
            save_video(env.frames, video)
        measurements = dict(peak_m=peak, fingers_m=env.data.qpos[7:9].tolist(),
                            tool_height_m=float(env.data.site("grasp_tcp").xpos[2]),
                            cubes_m=[env.data.body(f"cube{i}").xpos.tolist() for i in range(1,10)])
        measurements["expected_m"] = [[*slot("target", target), .012] if i == source
                                      else [*slot("source", i), .012] for i in range(1,10)]
        return dict(source=source, target=target, success=passed, peak_m=peak, measurements=measurements,
                    error_mm=1000*np.linalg.norm(env.data.body(f"cube{source}").xpos[:2]-slot("target",target)),
                    frames=len(env.frames), calls=[c.tool for c in execution.calls],
                    error=None if execution.ok else execution.error.message)
    finally:
        env.close()


def pack(policy, demos):
    composition = learn_steps([
        {"parameters": d["parameters"], "steps": [
            {"capability": name, "arguments": {"origin": d["parameters"][name]}}
            for name in ("pick", "place")]} for d in demos])
    return {"model": MODEL, "skills": policy, "transfer": composition}


def main(out):
    out.mkdir(parents=True, exist_ok=False)
    model = scene(Path("outputs/r1-assets")/REV)
    demos = [demonstration(model, *pair) for pair in TRAIN]
    (out/"demonstrations.json").write_text(json.dumps(demos, indent=2))
    policy = teach(demos)
    bundle = pack(policy, demos)
    (out/"skills.json").write_text(json.dumps(bundle, indent=2))
    results = [execute(model, bundle, *pair, out/"held-out.mp4" if i == 0 else None)
               for i, pair in enumerate(TEST)]
    (out/"results.json").write_text(json.dumps(results, indent=2))
    print(json.dumps(results))
    return all(r["success"] for r in results)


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
    args = parser.parse_args()
    if args.mode == "teach":
        passed = main(args.out)
    elif args.mode == "learn-live":
        from sol_live_learning import train
        passed = train(args.out, args.memory)
    else:
        bundle = json.loads(args.skill.read_text())
        model = scene(Path("outputs/r1-assets")/REV)
        result = execute(model, bundle, args.source, args.target, args.video)
        print(json.dumps(result))
        passed = result["success"]
    raise SystemExit(0 if passed else 1)
