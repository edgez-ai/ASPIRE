"""Application task: transfer an identified cube between two numbered 3x3 grids."""
import argparse
import json
from pathlib import Path
import math
import cv2

from cap_harness.resource_environment import Feedback, ResourceEnvironment
from table_arm import BINDING, TableArm, VIEW
from table_observer import DeviceSession


def center(region, slot):
    if region not in ("source","target") or slot not in range(1,10):
        raise ValueError("Expected source/target and a slot from 1 to 9")
    row,col=divmod(slot-1,3)
    return ((-.14 if region=="source" else .14)+(col-1)*.06,(1-row)*.06)


def transfer(source, target, recorded=None, *, view="front", advice=None, image_dir=None):
    a,b=center("source",source),center("target",target)
    objects={f"cube_{i}":center("source",i) for i in range(1,10)}
    markers=[center(region,i) for region in ("source","target") for i in range(1,10)]
    device=TableArm(objects,markers)
    class ControlFeedback:
        def evaluate(self,before,action,after,*,step,terminated,truncated):
            error=math.dist(after["xyz"],[action[k] for k in ("x","y","z")])
            return Feedback("step","arm.position_error",step,"positive" if error<.002 else "negative",
                            error<.002,terminated,truncated,metrics=dict(error_m=error))
    session=DeviceSession(device)
    env=ResourceEnvironment(session,BINDING,ControlFeedback())
    picked=f"cube_{source}"
    # Task phases are application code. The endpoint only receives metric setpoints.
    if advice is None:
        advice=dict(clearance_m=.12, grasp_height_m=.017, open_m=.072, closed_m=.022)
    trace=[]
    try:
        env.reset({})
        session.execute(VIEW,{0:view})
        initial=env.observe("objects")
        if image_dir:
            image_dir.mkdir(parents=True,exist_ok=True)
            cv2.imwrite(str(image_dir/"initial.png"),cv2.cvtColor(env.observe("image"),cv2.COLOR_RGB2BGR))
        if any(initial[k] is None or math.dist(initial[k][:2],xy)>.006 for k,xy in objects.items()):
            raise RuntimeError(f"Initial camera observation does not confirm the layout: {initial}")
        # Localize the source in the calibrated camera image; the empty destination
        # is defined by the worktable layout, not a camera pixel.
        a=initial[picked][:2]
        high,low,op,cl=(advice[k] for k in ("clearance_m","grasp_height_m","open_m","closed_m"))
        plan=[(a,high,op),(a,low,op),(a,low,cl),(a,high,cl),
              (b,high,cl),(b,low,cl),(b,low,op),(b,high,op),((0.,0.),high,op)]
        actions=[dict(x=x,y=y,z=z,opening=w) for (x,y),z,w in plan]
        if recorded is not None:
            actions=[sample["action"] for sample in recorded]
            if len(actions)!=len(plan):
                raise ValueError("Incomplete replay")
        for i,action in enumerate(actions):
            state,feedback=env.act(action)
            scene=env.observe("objects")
            if not feedback.success:
                raise RuntimeError(f"Position error at step {i+1}: {feedback.metrics}")
            if i in (3,4) and scene[picked] is None:
                raise RuntimeError(f"Insufficient camera evidence at step {i+1}")
            if i in (3,4) and (scene[picked][2]<.09 or math.dist(scene[picked][:2],state["xyz"][:2])>.025):
                raise RuntimeError(f"Grasp lost at step {i+1}")
            if recorded is not None:
                for name,position in scene.items():
                    prior=recorded[i]["objects"][name]
                    if (prior is None) != (position is None) or (prior is not None and math.dist(prior,position)>.002):
                        raise ValueError(f"Replay diverged at step {i+1}: {name}")
            trace.append(dict(action=action,state=state,objects=scene,feedback=feedback.payload()))
        for name,position in scene.items():
            expected=b if name==picked else objects[name]
            if position is None or math.dist(position,(*expected,.014))>.006:
                raise RuntimeError(f"{name} misplaced: {position}")
        if state["opening"] < max(.032, op-.002) or state["xyz"][2] < max(.05, high-.002):
            raise RuntimeError("Release or retraction incomplete")
        if image_dir:
            cv2.imwrite(str(image_dir/"final.png"),cv2.cvtColor(env.observe("image"),cv2.COLOR_RGB2BGR))
        return dict(source=source,target=target,view=view,advice=advice,initial_objects=initial,success=True,steps=trace,
                    # Simulator truth is reported only after the vision-based verdict.
                    audit_placement_mm=1000*math.dist(device.data.body(picked).xpos[:2],b),
                    unseen_object_frames=sum(v is None for row in trace for v in row["objects"].values()),
                    initial_max_error_mm=max(1000*math.dist(initial[k][:2],xy) for k,xy in objects.items()),
                    placement_error_mm=1000*math.dist(scene[picked][:2],b))
    finally:
        env.close()


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    cmd=parser.add_subparsers(dest="mode",required=True)
    rec=cmd.add_parser("transfer")
    rec.add_argument("--source",type=int,required=True,choices=range(1,10))
    rec.add_argument("--target",type=int,required=True,choices=range(1,10))
    rec.add_argument("--record",type=Path)
    rec.add_argument("--view",choices=("front","back","diagonal"),default="front")
    cmd.add_parser("replay").add_argument("file",type=Path)
    args=parser.parse_args()
    if args.mode=="replay":
        saved=json.loads(args.file.read_text(encoding="utf-8"))
        result=transfer(saved["source"],saved["target"],saved["steps"],view=saved["view"],advice=saved["advice"])
    else:
        result=transfer(args.source,args.target,view=args.view)
        if args.record:
            args.record.parent.mkdir(parents=True,exist_ok=True)
            args.record.write_text(json.dumps(result,indent=2),encoding="utf-8")
    print(json.dumps({k:v for k,v in result.items() if k!="steps"}))
