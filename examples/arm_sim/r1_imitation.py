"""Fit a local imitation policy for one repeatable R1 seven-axis transfer."""
import argparse
import json
from pathlib import Path

import cv2
import mujoco as mj
import numpy as np

from r1_seven import FRAME, GRIP, HOME, REV, STATE, TARGET, Simulation, demonstrate, placement_ok, save_video, scene, slot


def reset(model,seed):
    env=Simulation(model)
    rng=np.random.default_rng(seed)
    q=np.clip(HOME+rng.uniform(-.035,.035,7),*model.jnt_range[:7].T)
    env.data.qpos[:7]=q
    env.data.ctrl[:7]=q
    mj.mj_forward(model,env.data)
    return env


def feature(env):
    image=cv2.resize(env.read(FRAME),(32,24),interpolation=cv2.INTER_AREA)
    state=env.read(STATE)
    return np.r_[np.asarray(image,dtype=float).ravel()/255/5,
                 state["q"],np.array(state["finger_positions"])*45]


def train(model,path,source,target):
    feat,commands=[],[]
    for seed in range(5):
        env=reset(model,seed)
        try:
            def issue(resource,arguments):
                feat.append(feature(env))
                command=np.zeros(8)
                if resource==TARGET:
                    command[0]=1
                command[1:1+len(arguments)]=[arguments[i] for i in range(len(arguments))]
                commands.append(command)
                env.execute(resource,arguments)
            demonstrate(env,source,target,issue)
            if not placement_ok(env,source,target):
                raise RuntimeError(f"Unsuccessful teacher seed {seed}")
        finally:
            env.close()
    np.savez_compressed(path,features=feat,commands=commands,source=source,target=target)


def evaluate(model,weights,seed):
    env=reset(model,seed)
    env.recording=True
    source,target=int(weights["source"]),int(weights["target"])
    lifted=False
    try:
        for i in range(15):
            distances=np.linalg.norm(weights["features"]-feature(env),axis=1)
            cmd=weights["commands"][np.argmin(distances)]
            if cmd[0]:
                env.execute(TARGET,dict(enumerate(cmd[1:])))
            else:
                env.execute(GRIP,{0:cmd[1]})
            cube=env.data.body(f"cube{source}").xpos
            lifted |= bool(cube[2]>.055)
            free=env.data.site("grasp_tcp").xpos[2]>.055 and min(env.read(STATE)["finger_positions"])>-.002
            if lifted and free and placement_ok(env,source,target):
                error=np.linalg.norm(cube[:2]-slot("target",target))*1000
                return dict(seed=seed,steps=i+1,error_mm=error,frames=len(env.frames)),env.frames
        raise RuntimeError(f"No verified transfer within 15 decisions for seed {seed}")
    finally:
        env.close()


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("out",type=Path)
    p.add_argument("--dimensions",type=Path,default=Path(__file__).with_name("r1_dimensions.json"))
    p.add_argument("--assets",type=Path,default=Path("outputs/r1-assets"))
    args=p.parse_args()
    args.out.mkdir(parents=True,exist_ok=False)
    m=scene(args.assets/REV,args.dimensions)
    model_path=args.out/"policy.npz"
    train(m,model_path,3,7)
    results=[]
    with np.load(model_path) as weights:
        for seed in (101,102,103):
            result,frames=evaluate(m,weights,seed)
            if seed==101:
                save_video(frames,args.out/"r1-seven-trained.mp4")
            results.append(result)
            print(result,flush=True)
    (args.out/"results.json").write_text(json.dumps(dict(train_seeds=list(range(5)),source=3,target=7,
        dimensions=json.loads(args.dimensions.read_text(encoding="utf-8-sig")),tests=results),indent=2))
