"""Derive a reusable table-frame transfer from a verified R1 demonstration."""
import argparse
import json
from pathlib import Path

import mujoco as mj
import numpy as np

from cap_harness.parameterized_skill import relative_argument
from cap_harness.registry import ToolRegistry
from cap_harness.runtime import ProgramExecutor
from r1_seven import GRIP, TARGET, REV, Simulation, demonstrate, placement_ok, scene, slot, solve


def finger_step(travel):
    return {"capability": "set_fingers", "arguments": {"travel": {"literal": travel}}}


def waypoint_step(position, rotation):
    return {"capability": "move_tool", "arguments": {
        "position": position, "rotation": {"literal": rotation}}}


def extract(model, source, target):
    env = Simulation(model)
    fk = mj.MjData(model)
    origins = {"pick": slot("source", source), "place": slot("target", target)}
    steps = []

    def record(resource, args):
        if resource == GRIP:
            steps.append(finger_step(args[0]))
        else:
            # Convert the demonstrated joint target into a tool waypoint before
            # motor tracking error. Attach it to the nearest demonstrated origin.
            fk.qpos[:7] = [args[i] for i in range(7)]
            mj.mj_forward(model, fk)
            tcp = fk.site("grasp_tcp")
            anchor = min(origins, key=lambda k: np.linalg.norm(tcp.xpos[:2]-origins[k]))
            position = relative_argument(tcp.xpos.tolist(), anchor,
                                         {k: [*xy.tolist(), 0.] for k, xy in origins.items()})
            steps.append(waypoint_step(position, tcp.xmat.reshape(3,3).tolist()))
        env.execute(resource,args)

    try:
        demonstrate(env,source,target,record)
        if not placement_ok(env,source,target):
            raise RuntimeError("Training demonstration failed placement check")
        return dict(schema_version=2, frame="table", units="m", trained_on=[source,target], steps=steps)
    finally:
        env.close()


def pick_place(env, skill, pick_position, place_position, on_step=None):
    """Positions are 3-D table-frame origins (metres), at the support surface."""
    origins = {"pick": np.asarray(pick_position), "place": np.asarray(place_position)}
    if skill["frame"] != "table" or skill["units"] != "m" or any(
        p.shape != (3,) or not np.isfinite(p).all() for p in origins.values()
    ):
        raise ValueError("Expected two finite table-frame positions in metres")
    registry = ToolRegistry(shared_public_names={"move_tool", "set_fingers", "pick_place"})

    @registry.register(name="move_tool", layer="atomic", capability="motion", public=True)
    def move_tool(position, rotation):
        q = solve(env, np.asarray(position), np.asarray(rotation))
        env.execute(TARGET, dict(enumerate(q)))

        if on_step:
            on_step()

    @registry.register(name="set_fingers", layer="atomic", capability="grip", public=True)
    def set_fingers(travel):
        env.execute(GRIP, {0: travel})
        if on_step:
            on_step()

    version = skill.get("schema_version", 1)
    steps = skill["steps"]
    if version == 1:
        steps = [finger_step(s["finger_slide_m"]) if "finger_slide_m" in s else
                 waypoint_step({"parameter": s["anchor"], "offset": s["offset_m"]}, s["rotation"])
                 for s in steps]
    elif version != 2:
        raise ValueError(f"Unsupported transfer skill version: {version}")
    registry.register_skill("pick_place", ("pick", "place"), steps)
    program = f"pick_place({origins['pick'].tolist()!r}, {origins['place'].tolist()!r})"
    execution = ProgramExecutor(registry).execute_program(program)
    if not execution.ok:
        raise RuntimeError(execution.error.message)
    return execution

def verify(model,skill,source,target):
    env = Simulation(model)
    dst = slot("target",target)
    cube = env.data.body(f"cube{source}")
    heights = []
    try:
        pick_place(env, skill, np.r_[slot("source",source),0.], np.r_[dst,0.],
                   lambda: heights.append(float(cube.xpos[2])))
        released = min(env.data.qpos[7:9]) > -.002
        passed = max(heights) > .055 and released and env.data.site("grasp_tcp").xpos[2]>.055 and placement_ok(env,source,target)
        return dict(success=bool(passed),peak_height_m=max(heights),error_mm=1000*np.linalg.norm(cube.xpos[:2]-dst))
    except RuntimeError as err:
        return dict(success=False,reason=str(err))
    finally:
        env.close()


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets",type=Path,default=Path("outputs/r1-assets"))
    parser.add_argument("--dimensions",type=Path)
    cmd=parser.add_subparsers(dest="mode",required=True)
    teach=cmd.add_parser("teach")
    teach.add_argument("skill",type=Path)
    test=cmd.add_parser("run")
    test.add_argument("skill",type=Path)
    test.add_argument("--source",type=int,choices=range(1,10),required=True)
    test.add_argument("--target",type=int,choices=range(1,10),required=True)
    args=parser.parse_args()
    model=scene(args.assets/REV,args.dimensions)
    if args.mode=="teach":
        skill=extract(model,3,7)
        args.skill.parent.mkdir(parents=True,exist_ok=True)
        args.skill.write_text(json.dumps(skill,indent=2))
    else:
        result=verify(model,json.loads(args.skill.read_text()),args.source,args.target)
        print(json.dumps(result))
        raise SystemExit(0 if result["success"] else 1)
