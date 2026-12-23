"""MuJoCo planar arm behind the same local resource contract as PushT."""
import math
from pathlib import Path

import mujoco
import numpy as np

from cap_harness.resource_environment import Binding, Feedback, Resource, ResourceEnvironment


CAP, RESET, MOVE, STATE = [Resource("planar-arm", f"/33010/0/{i}") for i in range(4)]
IMAGE = Resource("arm-camera", "/33001/0/0")
TOLERANCE_M = 0.002


class ArmTransport:
    def __init__(self, budget):
        if budget < 1:
            raise ValueError("Positive action budget required")
        self.budget = budget
        self.model = mujoco.MjModel.from_xml_path(str(Path(__file__).with_name("planar_arm.xml")))
        self.data = mujoco.MjData(self.model)
        self.renderer = None
        self.steps = None

    def snapshot(self):
        tip = self.data.site("tip").xpos[:2]
        goal = self.data.site("goal").xpos[:2]
        error = float(np.linalg.norm(tip - goal))
        success = error <= TOLERANCE_M and np.linalg.norm(self.data.qvel) <= 0.02
        return dict(tip_xy_m=tip.tolist(), goal_xy_m=goal.tolist(), joints_rad=self.data.qpos.tolist(),
                    speed_rad_s=self.data.qvel.tolist(), error_m=error, terminated=bool(success),
                    truncated=self.steps >= self.budget and not success)

    def read(self, resource):
        if resource == CAP:
            return dict(action_space={a: dict(type="number", unit="m", minimum=-.35, maximum=.35)
                                      for a in ("x", "y")}, frame="arm_base_xy",
                        action="absolute Cartesian waypoint", tolerance_m=TOLERANCE_M)
        if self.steps is None:
            raise RuntimeError("Reset required")
        if resource == STATE:
            return self.snapshot()
        if resource == IMAGE:
            if self.renderer is None:
                self.renderer = mujoco.Renderer(self.model, height=224, width=224)
            self.renderer.update_scene(self.data, camera="overhead")
            return self.renderer.render()
        raise KeyError(resource)

    def execute(self, resource, arguments):
        if resource == RESET:
            rng = np.random.default_rng(arguments[0])
            self.model.site("goal").pos[:2] = rng.uniform([.12,.08],[.23,.20])
            mujoco.mj_resetData(self.model,self.data)
            self.data.qpos[:] = [-.65, 1.]
            self.data.ctrl[:] = self.data.qpos
            mujoco.mj_forward(self.model,self.data)
            self.steps = 0
            return
        if resource != MOVE:
            raise KeyError(resource)
        state = self.read(STATE)
        if state["terminated"] or state["truncated"]:
            raise RuntimeError("Episode finished")
        x, y = float(arguments[0]), float(arguments[1])
        cosine = (x*x+y*y-.2**2-.15**2)/(2*.2*.15)
        if not -1 <= cosine <= 1:
            raise ValueError("Waypoint outside arm workspace")
        elbow = math.acos(cosine)
        shoulder = math.atan2(y,x)-math.atan2(.15*math.sin(elbow),.2+.15*cosine)
        target = np.array([shoulder, elbow])
        limits = self.model.actuator_ctrlrange
        if np.any(target < limits[:,0]) or np.any(target > limits[:,1]):
            raise ValueError("Waypoint exceeds joint limits")
        self.data.ctrl[:] = target
        mujoco.mj_step(self.model,self.data,nstep=200)
        mujoco.mj_forward(self.model,self.data)
        self.steps += 1

    def close(self):
        if self.renderer is not None:
            self.renderer.close()


class ReachEvaluator:
    def evaluate(self, before, action, after, *, step, terminated, truncated):
        gain = before["error_m"] - after["error_m"]
        verdict = "positive" if gain > .0001 else "negative" if gain < -.0001 else "uncertain"
        return Feedback("step", "arm.tip_distance", step, verdict, terminated, terminated, truncated,
                        metrics=dict(error_m=after["error_m"], progress_m=gain))


def arm_environment(budget):
    return ResourceEnvironment(ArmTransport(budget),
        Binding(CAP, RESET, MOVE, {"state":STATE,"image":IMAGE}, {"x":0,"y":1}), ReachEvaluator())
