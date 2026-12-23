"""Network bindings for the R1 joint controller and the independent RGB-D endpoint."""
import mujoco as mj
import numpy as np

from cap_harness.leshan_transport import LeshanTransport
from cap_harness.resource_environment import Resource
from r1_observer import board_grids
from r1_dimensions import validate_dimensions
from r1_seven import DIMENSIONS, FRAME, REV, STATE, scene

LANDMARKS = Resource(FRAME.endpoint, "/33001/0/1")


class RemoteArm(LeshanTransport):
    def __init__(self, assets, base_url, arm, camera, dimensions=None):
        if arm == camera:
            raise ValueError("Arm and camera must have distinct endpoint names")
        super().__init__(base_url, {STATE.endpoint: arm, FRAME.endpoint: camera})
        if dimensions is None:
            profile = self.read(DIMENSIONS)
            if (not isinstance(profile, dict) or profile.get("schema") != 1
                    or profile.get("model_revision") != REV):
                raise ValueError("Incompatible endpoint kinematic model or calibration schema")
            dimensions = validate_dimensions(profile.get("dimensions"))
        self.model = scene(assets, dimensions)  # IK/FK using the selected calibration
        self.frames = []


class RemoteObserver:
    def __init__(self, arm):
        self.arm = arm
        self.fk = mj.MjData(arm.model)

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
        return dict(cubes_m=cubes, grids=board_grids(landmarks["markers_m"]),
                    finger_positions=state["finger_positions"],
                    tool_xyz=self.fk.site("grasp_tcp").xpos.tolist())

    def close(self):
        pass
