"""Record a Sol reach demonstration or replay it without model calls."""
import argparse
import json
from pathlib import Path
import numpy as np
from arm_resources import arm_environment


def verify(actual, expected):
    for key in ("tip_xy_m", "goal_xy_m", "joints_rad", "speed_rad_s", "error_m"):
        np.testing.assert_allclose(actual[key], expected[key], rtol=0, atol=1e-7)
    for key in ("terminated", "truncated"):
        if actual[key] != expected[key]:
            raise ValueError(f"{key} differs from demonstration")


def run(path, replay, seed, budget):
    if replay:
        record = json.loads(path.read_text(encoding="utf-8"))
        seed, budget = record["seed"], record["budget"]
    elif path.exists():
        raise FileExistsError(path)
    env = arm_environment(budget)
    try:
        state = env.reset({0:seed})
        if replay:
            verify(state, record["initial"])
        else:
            from cap_harness.model_client import ask
            record = dict(seed=seed, budget=budget, model="gpt-6.2-sol", initial=state, steps=[])
        for i in range(len(record["steps"]) if replay else budget):
            if replay:
                sample = record["steps"][i]
                action = sample["action"]
            else:
                prompt = ("Reach goal_xy_m with the simulated arm tip, then settle. "
                          "Choose an absolute reachable x,y waypoint in metres. "
                          + json.dumps(dict(capabilities=env.describe(), observation=state,
                                      last_feedback=record["steps"][-1]["feedback"] if i else None)))
                fields = {k:{f:v[f] for f in ("type","minimum","maximum")}
                          for k,v in env.describe()["action_space"].items()}
                action = ask(prompt,fields,model=record["model"])
            state, feedback = env.act(action)
            if replay:
                verify(state,sample["after"])
            else:
                record["steps"].append(dict(action=action, after=state, feedback=feedback.payload()))
            if state["terminated"] or state["truncated"]:
                break
        if not state["terminated"] or (replay and i+1 != len(record["steps"])):
            raise RuntimeError("Trajectory did not finish at the intended target")
        if not replay:
            path.parent.mkdir(parents=True,exist_ok=True)
            path.write_text(json.dumps(record,indent=2),encoding="utf-8")
        print(json.dumps(dict(steps=i+1,error_mm=1000*state["error_m"],success=True)))
    finally:
        env.close()


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=("record","replay"))
    parser.add_argument("file",type=Path)
    parser.add_argument("--seed",type=int,default=7)
    parser.add_argument("--budget",type=int,default=12)
    args=parser.parse_args()
    run(args.file,args.mode=="replay",args.seed,args.budget)
