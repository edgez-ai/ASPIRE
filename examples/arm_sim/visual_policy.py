"""CPU nearest-neighbour behaviour cloning for the simulated prismatic arm."""
import argparse
import json
from pathlib import Path

import numpy as np

from grid_transfer import center, transfer
from table_arm import BOUNDS, CLOUD, ENCODERS, MOTOR_TARGET, RESET, FRAME, VIEW, TableArm
from table_observer import DeviceSession, TableObserver


def representation(q, cube, goal):
    # Object- and goal-relative observations generalize across numbered slots.
    q, cube, goal = np.asarray(q), np.asarray(cube), np.asarray(goal)
    feature = [np.linalg.norm(q[:2]-cube[:2])/.05, np.linalg.norm(q[:2]-goal)/.08,
               q[2]/.04, q[3]/.016, cube[2]/.04,
               np.linalg.norm(cube[:2]-goal)/.08]
    anchors = np.array([q[:2], cube[:2], goal, [0.,0.]])
    return np.array(feature), anchors


def train(path):
    features, labels = [], []
    sources = []
    for source in range(1,10):
        target = 10-source
        trace = transfer(source,target,view="front")
        q = [0.,0.,.12,.072]
        objects = trace["initial_objects"]
        for row in trace["steps"]:
            cube = objects[f"cube_{source}"]
            if cube is None:
                raise RuntimeError("Teacher object occluded")
            feature, anchors = representation(q,cube,center("target",target))
            a = row["action"]
            # Encode the demonstrated motor command relative to its nearest landmark.
            xy = np.array([a["x"],a["y"]])
            distances = np.linalg.norm(anchors-xy,axis=1)
            anchor = distances.argmin()
            features.append(feature)
            labels.append([anchor, *(xy-anchors[anchor]), a["z"], a["opening"]])
            q = [*row["state"]["xyz"],row["state"]["opening"]]
            objects = row["objects"]
        sources.append([source,target])
    path.parent.mkdir(parents=True,exist_ok=True)
    np.savez(path,features=features,labels=labels,train_pairs=sources)


def evaluate(weights,source,target,view,seed,wrong_image=False,recorder=None):
    rng = np.random.default_rng(seed)
    objects = {f"cube_{i}":np.array(center("source",i))+rng.uniform(-.005,.005,2) for i in range(1,10)}
    marks = [center(r,i) for r in ("source","target") for i in range(1,10)]
    device = TableArm(objects,marks)
    session = DeviceSession(device)
    picked = f"cube_{source}"
    goal = np.array(center("target",target))
    actions = []
    try:
        session.execute(RESET,{})
        session.execute(VIEW,{0:view})
        if recorder is not None:
            def capture():
                recorder.capture(device.data.time, lambda: session.read(FRAME))
            capture()
            device.on_motion_tick = capture
        for _ in range(16):
            seen = session.read(CLOUD)
            visual_id = f"cube_{source%9+1}" if wrong_image else picked
            cube = seen[visual_id]
            if cube is None:
                break
            q = session.read(ENCODERS)
            feature, anchors = representation(q,cube,goal)
            nearest = np.linalg.norm(weights["features"]-feature,axis=1).argmin()
            anchor, dx, dy, z, opening = weights["labels"][nearest]
            xy = anchors[int(anchor)]+[dx,dy]
            command = np.array([*xy,z,opening])
            command = np.clip(command,*np.array(BOUNDS).T)
            session.execute(MOTOR_TARGET,dict(enumerate(command.tolist())))
            if recorder is not None:
                capture()
            actions.append(command.tolist())
            # Oracle only scores completed actions, never enters policy features.
            error = np.linalg.norm(device.data.body(picked).xpos-[*goal,.014])
            released = session.read(ENCODERS)
            others_ok = all(np.linalg.norm(device.data.body(k).xpos-[*v,.014])<.006
                            for k,v in objects.items() if k!=picked)
            if error<.006 and others_ok and released[2]>.09 and released[3]>.055:
                return dict(success=True,actions=actions)
        return dict(success=False,actions=actions)
    finally:
        session.close()


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out",type=Path)
    args=parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=False)
    path=args.out/"policy.npz"
    train(path)
    results=[]
    with np.load(path) as weights:
        for i,(src,dst) in enumerate(((3,4),(1,3),(5,8))):
            for view in TableObserver.VIEWS:
                for wrong in (False,True):
                    outcome=evaluate(weights,src,dst,view,3400+i,wrong_image=wrong)
                    results.append(dict(source=src,target=dst,seed=3400+i,view=view,
                                        wrong_object_observation=wrong,**outcome))
                    (args.out/"results.json").write_text(json.dumps(results,indent=2))
                    print(src,dst,view,wrong,outcome["success"],len(outcome["actions"]),flush=True)
