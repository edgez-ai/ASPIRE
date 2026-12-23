"""Freeze Sol's table-frame settings from a front view, then vary camera pose."""
import argparse
import json
from pathlib import Path
import cv2

from cap_harness.model_client import ask
from grid_transfer import center, transfer
from table_arm import TableArm, RESET, VIEW, FRAME
from table_observer import DeviceSession, TableObserver


def teach():
    objects={f"cube_{i}":center("source",i) for i in range(1,10)}
    scene=DeviceSession(TableArm(objects,[center(r,i) for r in ("source","target") for i in range(1,10)]))
    try:
        scene.execute(RESET,{})
        scene.execute(VIEW,{0:"front"})
        ok,img=cv2.imencode(".png",cv2.cvtColor(scene.read(FRAME),cv2.COLOR_RGB2BGR))
        if not ok:
            raise RuntimeError("Image encoding failed")
        limits={"clearance_m":(.08,.14),"grasp_height_m":(.015,.020),
                "open_m":(.05,.072),"closed_m":(.022,.025)}
        fields={k:dict(type="number",minimum=lo,maximum=hi) for k,(lo,hi) in limits.items()}
        reply=ask("Select reusable physical grasp settings for this calibrated table, independent "
                  "of camera viewpoint. All cubes have 28 mm edges. Finger pads extend 12 mm "
                  "above and below their centre; table z=0. Jaw opening is inner separation. "
                  "The task is to lift a single cube, carry it clear, lower and release it. "
                  "Return parameters in metres for the existing transfer sequence.",fields,img.tobytes(),
                  model="gpt-6.2-sol")
        if set(reply)!=set(limits) or not all(lo<=reply[k]<=hi for k,(lo,hi) in limits.items()):
            raise ValueError("Invalid grasp settings")
        return reply
    finally:
        scene.close()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out",type=Path)
    parser.add_argument("--advice",type=Path,help="Use saved Sol settings offline")
    args=parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=False)
    advice=json.loads(args.advice.read_text()) if args.advice else teach()
    (args.out/"advice.json").write_text(json.dumps(advice,indent=2))
    results=[]
    for src,dst in ((3,7),(1,9),(5,5)):
        for view in TableObserver.VIEWS:
            folder=args.out/f"{src}-{dst}-{view}"
            try:
                trace=transfer(src,dst,view=view,advice=advice,image_dir=folder)
                (folder/"trace.json").write_text(json.dumps(trace,indent=2))
                result={k:v for k,v in trace.items() if k not in ("steps","advice")}
            except RuntimeError as err:
                result=dict(source=src,target=dst,view=view,success=False,error=str(err))
            results.append(result)
            (args.out/"results.json").write_text(json.dumps(results,indent=2))
            print(result,flush=True)


if __name__=="__main__":
    main()
