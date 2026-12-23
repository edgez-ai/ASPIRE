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


GOAL_POSE = (256., 256., np.pi/4)


def color_mask(image, colors):
    mask = np.zeros(image.shape[:2], dtype=bool)
    for color in colors:
        mask |= (image == color).all(axis=2)
    return mask


def t_pose(mask):
    y,x = np.nonzero(mask)
    xy = np.column_stack((x,y))
    if len(xy) < 5100:
        raise ValueError("Camera observation uncertain: T not sufficiently visible")
    centre = xy.mean(axis=0)
    # The long axis points toward the T stem (the longer tail of the projection).
    _, axes = np.linalg.eigh(np.cov(xy.T))
    axis = axes[:, -1]
    projection = (xy-centre) @ axis
    if np.mean(projection**3) < 0:
        axis = -axis
    angle = np.arctan2(-axis[0], axis[1])
    origin = centre - axis * (3600*15+2700*75)/6300
    return [*origin,angle]


def camera_snapshot(image, target):
    block = color_mask(image,[(119,136,153), (143,163,184)])
    y,x = np.nonzero(color_mask(image,[(65,105,225), (78,126,255)]))
    if len(x) < 80:
        raise ValueError("Camera observation uncertain: pusher occluded")
    # Register the visually calibrated target stencil to the visible T. This
    # compensates for the thick debug-draw outline and minor pusher occlusion.
    import cv2
    reference = t_pose(target)
    current = t_pose(block)
    angle = current[2]-reference[2]
    rotation = np.array([[np.cos(angle),-np.sin(angle)],[np.sin(angle),np.cos(angle)]])
    warp = np.column_stack((rotation, current[:2]-rotation@reference[:2])).astype("float32")
    try:
        aligned = cv2.warpAffine(target.astype("float32"),warp,(512,512))
        quality, adjustment = cv2.findTransformECC(aligned, block.astype("float32"), np.eye(2,3,dtype="float32"),
            cv2.MOTION_EUCLIDEAN,(cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS,25,.0001))
    except cv2.error as err:
        raise ValueError("Camera observation uncertain: T registration failed") from err
    warp = adjustment @ np.vstack((warp,[0,0,1]))
    if quality < .80:
        raise ValueError("Camera observation uncertain: weak T outline match")
    reconstructed = cv2.warpAffine(target.astype("uint8"),warp,(512,512),flags=cv2.INTER_NEAREST)
    coverage = 100 * np.count_nonzero(reconstructed & target) / np.count_nonzero(target)
    pose = warp[:,:2] @ reference[:2] + warp[:,2]
    return [x.mean(),y.mean(),*pose,np.arctan2(warp[1,0],warp[0,0])+reference[2]], coverage


class PushTTransport:
    def __init__(self, limit, observed):
        self.observed = observed
        self.limit = limit
        self.steps = 0
        self.env = gym.make("gym_pusht/PushT-v0", obs_type="state", render_mode="rgb_array",
                            max_episode_steps=limit, **({"visualization_width":512,"visualization_height":512} if observed else {}))
        self.snapshot = None
        self.goal = GOAL_POSE
        if observed:
            # Commission the fixed camera from actual green pixels across clear views.
            self.target = np.zeros((512,512),dtype=bool)
            for seed in range(8):
                self.env.reset(seed=seed)
                self.target |= color_mask(self.env.render(),[(144,238,144)])
            self.goal = t_pose(self.target)


    def read(self, resource):
        if resource == CAPABILITIES:
            space = self.env.action_space
            return dict(action_space={k:dict(type="number",minimum=float(lo),maximum=float(hi),
                        unit="PushT world unit") for k,lo,hi in zip(("x","y"),space.low,space.high)},
                        frame="arena_xy", goal=list(self.goal),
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
            self.steps = 0
            coverage = 0 if self.observed else float(self.env.unwrapped._get_coverage())
            done = truncated = False
        elif resource == TARGET:
            if not self.snapshot or self.snapshot["terminated"] or self.snapshot["truncated"]:
                raise RuntimeError("No active episode")
            action = np.asarray([arguments[0], arguments[1]], dtype=self.env.action_space.dtype)
            if not self.env.action_space.contains(action):
                raise ValueError("Invalid PushT target")
            state, _, done, truncated, info = self.env.step(action)
            self.steps += 1
            coverage = 0 if self.observed else float(info["coverage"])
            if not self.observed and bool(done) != (coverage > self.env.unwrapped.success_threshold):
                raise RuntimeError("Inconsistent simulator success signal")
        else:
            raise KeyError(resource)
        if self.observed:
            state, pct = camera_snapshot(self.env.render(), self.target)
            self.snapshot = dict(pose=state, coverage_pct=pct, terminated=pct > 95,
                                 truncated=self.steps >= self.limit and pct <= 95)
            return
        if not np.isfinite(state).all() or not 0 <= coverage <= 1.00000001:
            raise RuntimeError("Invalid PushT observation")
        self.snapshot = dict(pose=state.tolist(), coverage_pct=100*coverage,
                             terminated=bool(done), truncated=bool(truncated))

    def close(self):
        self.env.close()


class PushTEvaluator:
    def __init__(self, observed):
        self.observed = observed

    def evaluate(self, before, action, after, *, step, terminated, truncated):
        score = after["coverage_pct"]
        change = score - before["coverage_pct"]
        tolerance = 1. if self.observed else 0.
        verdict = "positive" if change > tolerance else "negative" if change < -tolerance else "uncertain"
        return Feedback("step", "pusht.camera" if self.observed else "pusht.coverage", step, verdict, terminated, terminated, truncated,
                        score/100, dict(coverage_pct=score, change_pp=change))


def pusht_environment(limit, *, observed=True):
    binding = Binding(CAPABILITIES, RESET, TARGET, {"state":STATE,"image":FRAME}, {"x":0,"y":1})
    return ResourceEnvironment(PushTTransport(limit, observed), binding, PushTEvaluator(observed))
