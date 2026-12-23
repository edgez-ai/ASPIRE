"""Network bindings for the R1 joint controller and the independent camera endpoint."""
from pathlib import Path
from time import monotonic

import mujoco as mj
import numpy as np

from cap_harness.leshan_transport import LeshanTransport
from cap_harness.resource_environment import Resource
from r1_observer import ArmObserver, ObjectTracks, board_grids
from observed_registration import register
from r1_dimensions import validate_dimensions
from r1_seven import DIMENSIONS, FRAME, REV, STATE, scene

LANDMARKS = Resource(FRAME.endpoint, "/33001/0/1")


class RemoteArm(LeshanTransport):
    def __init__(self, assets, base_url, arm, camera, dimensions=None):
        if arm == camera:
            raise ValueError("Arm and camera must have distinct endpoint names")
        super().__init__(base_url, {STATE.endpoint: arm, FRAME.endpoint: camera})
        self.model = observed_model(self.read, assets, dimensions)
        self.frames = []


def observed_model(read, assets, dimensions=None):
    profile = read(DIMENSIONS)
    if profile.get("schema") != 2 or profile.get("model_revision") != REV:
        raise ValueError("Expected R1 calibration with factory base-tag geometry")
    if dimensions is not None:
        raise ValueError("Replay obtains dimensions from the arm endpoint")
    model = scene(assets, validate_dimensions(profile["dimensions"]), kinematics_only=True)
    observed = read(LANDMARKS).get("base_tags_m", {})
    if not all(str(i) in observed for i in range(3)):
        raise ValueError("Cannot localize base: three camera-observed tags required")
    rotation, translation = register(profile["base_tag_centers_m"], [observed[str(i)] for i in range(3)])
    base = model.body("base_link")
    base.pos[:] = translation
    mj.mju_mat2Quat(base.quat, rotation.ravel())
    return model


class LocalArm:
    """Same resource interface as Leshan, with an independent controller model."""
    def __init__(self, plant, camera):
        def read(resource):
            return camera.landmarks() if resource == LANDMARKS else plant.read(resource)
        self.read = read
        self.execute = plant.execute
        self.model = observed_model(read, Path("outputs/r1-assets") / REV)

    def close(self):
        pass


def local_devices(plant):
    camera = ArmObserver(plant)
    try:
        arm = LocalArm(plant, camera)
    except BaseException:
        camera.close()
        raise
    observer = RemoteObserver(arm)
    observer.close = camera.close
    return arm, observer


class RemoteObserver:
    def __init__(self, arm):
        self.arm = arm
        self.fk = mj.MjData(arm.model)
        self.tracker = ObjectTracks()

    def read(self):
        landmarks = self.arm.read(LANDMARKS)
        state = self.arm.read(STATE)
        joints = np.asarray(state["q"], dtype=float)
        if joints.shape != (7,) or not np.isfinite(joints).all():
            raise ValueError("Invalid measured R1 joint positions")
        fingers = np.asarray(state["finger_positions"], dtype=float)
        if fingers.shape != (2,) or not np.isfinite(fingers).all():
            raise ValueError("Invalid measured finger positions")
        cubes = landmarks["cubes_m"]
        if len(cubes) != 9:
            raise ValueError("Expected nine object observations, including unknowns")
        points = [*landmarks["markers_m"].values(), *(p for p in cubes if p is not None)]
        if any(np.shape(p) != (3,) or not np.isfinite(p).all() for p in points):
            raise ValueError("Invalid observed position in table coordinates")
        self.fk.qpos[:7] = joints
        mj.mj_forward(self.arm.model, self.fk)
        tool = self.fk.site("grasp_tcp").xpos.tolist()
        tracks = self.tracker.update(state.get("timestamp_s", monotonic()), tool, fingers, cubes)
        return dict(tracks=tracks, cubes_m=cubes, grids=board_grids(landmarks["markers_m"]),
                    finger_positions=state["finger_positions"],
                    tool_xyz=self.fk.site("grasp_tcp").xpos.tolist())

    def close(self):
        pass
