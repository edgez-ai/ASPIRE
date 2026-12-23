"""Local PushT LwM2M resource binding. Object IDs are application-local."""
import gymnasium as gym
import gym_pusht
import numpy as np

from cap_harness.resource_environment import Binding, Feedback, Resource, ResourceEnvironment


CAPABILITIES = Resource("pusht-actuator", "/33000/0/0")
RESET = Resource("pusht-actuator", "/33000/0/1")
TARGET = Resource("pusht-actuator", "/33000/0/2")
STATE = Resource("pusht-actuator", "/33000/0/3")
FRAME = Resource("pusht-camera", "/33001/0/0")


class PushTTransport:
    def __init__(self, limit):
        self.env = gym.make("gym_pusht/PushT-v0", obs_type="state", render_mode="rgb_array",
                            max_episode_steps=limit)
        self.snapshot = None

    def read(self, resource):
        if resource == CAPABILITIES:
            space = self.env.action_space
            return dict(action_space={k:dict(type="number",minimum=float(lo),maximum=float(hi),
                        unit="PushT world unit") for k,lo,hi in zip(("x","y"),space.low,space.high)},
                        frame="arena_xy", goal=list(self.env.unwrapped.goal_pose),
                        observations=["state","image"])
        if self.snapshot is None:
            raise RuntimeError("Reset required")
        if resource == STATE:
            return dict(self.snapshot, pose=self.snapshot["pose"].copy())
        if resource == FRAME:
            return self.env.render()
        raise KeyError(resource)

    def execute(self, resource, arguments):
        if resource == RESET:
            state, _ = self.env.reset(seed=arguments[0])
            coverage = float(self.env.unwrapped._get_coverage())
            done = truncated = False
        elif resource == TARGET:
            if not self.snapshot or self.snapshot["terminated"] or self.snapshot["truncated"]:
                raise RuntimeError("No active episode")
            action = np.asarray([arguments[0], arguments[1]], dtype=self.env.action_space.dtype)
            if not self.env.action_space.contains(action):
                raise ValueError("Invalid PushT target")
            state, _, done, truncated, info = self.env.step(action)
            coverage = float(info["coverage"])
            if bool(done) != (coverage > self.env.unwrapped.success_threshold):
                raise RuntimeError("Inconsistent simulator success signal")
        else:
            raise KeyError(resource)
        if not np.isfinite(state).all() or not 0 <= coverage <= 1.00000001:
            raise RuntimeError("Invalid PushT observation")
        self.snapshot = dict(pose=state.tolist(), coverage_pct=100*coverage,
                             terminated=bool(done), truncated=bool(truncated))

    def close(self):
        self.env.close()


class PushTEvaluator:
    def evaluate(self, before, action, after, *, step, terminated, truncated):
        score = after["coverage_pct"]
        change = score - before["coverage_pct"]
        verdict = "positive" if change > 0 else "negative" if change < 0 else "uncertain"
        return Feedback("step", "pusht.coverage", step, verdict, terminated, terminated, truncated,
                        score/100, dict(coverage_pct=score, change_pp=change))


def pusht_environment(limit):
    binding = Binding(CAPABILITIES, RESET, TARGET, {"state":STATE,"image":FRAME}, {"x":0,"y":1})
    return ResourceEnvironment(PushTTransport(limit), binding, PushTEvaluator())
