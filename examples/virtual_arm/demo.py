"""Local LwM2M-style arm demo. Run: python examples/virtual_arm/demo.py

Private demo object /32769/0 (provisional ID), six simulated joints:
  0/{joint} RW  staged target in degrees, joint index 0..5
  1/{joint} R   simulated position in degrees
  2         E   start moving toward a snapshot of the staged targets
  3         E   stop at the current position
  4         R   state: idle or moving

Call tick() once per simulation step. Limits and speed are synthetic.
All operations are in memory. No CoAP transport or hardware bus is opened.
"""

from math import copysign, isfinite

BASE = "/32769/0"
JOINT_COUNT = 6


class VirtualArm:
    def __init__(self):
        self._target = [0.0] * JOINT_COUNT
        self._position = self._target.copy()
        self._active = None

    @staticmethod
    def _joint(path, resource):
        prefix = f"{BASE}/{resource}/"
        for joint in range(JOINT_COUNT):
            if path == f"{prefix}{joint}":
                return joint
        raise KeyError(path)

    def read(self, path):
        if path == f"{BASE}/4":
            return "idle" if self._active is None else "moving"
        if path.startswith(f"{BASE}/0/"):
            return self._target[self._joint(path, 0)]
        return self._position[self._joint(path, 1)]

    def write(self, path, value):
        joint = self._joint(path, 0)
        if type(value) not in (int, float) or not -90 <= value <= 90:
            raise ValueError("Expected a target in [-90, 90] degrees")
        self._target[joint] = float(value)

    def execute(self, path):
        if path == f"{BASE}/3":
            self._active = None
        elif path == f"{BASE}/2":
            if self._active is not None:
                raise RuntimeError("Arm is moving")
            if self._position != self._target:
                self._active = self._target.copy()
        else:
            raise KeyError(path)

    def tick(self, seconds):
        if not isfinite(seconds) or seconds < 0:
            raise ValueError("Expected nonnegative finite simulation time")
        if self._active is None:
            return
        step = 30.0 * seconds
        for joint, goal in enumerate(self._active):
            delta = goal - self._position[joint]
            if abs(delta) <= step:
                self._position[joint] = goal
            else:
                self._position[joint] += copysign(step, delta)
        if self._position == self._active:
            self._active = None


CAMERA = "/32770/0"


class VirtualCamera:
    """Mock object: 0 E capture, 1 R frame number, 2 R PGM bytes, 3 R marker x.

    This synthetic 61x9 view projects joint 0 onto a horizontal pixel axis.
    Reads return the last captured frame, even if the arm has since moved.
    """

    def __init__(self, arm):
        self._arm = arm
        self._sequence = 0
        self._pixels = b""
        self._marker_x = None

    def execute(self, path):
        if path != f"{CAMERA}/0":
            raise KeyError(path)
        angle = self._arm.read(f"{BASE}/1/0")
        self._marker_x = round((angle + 90) / 3)
        pixels = bytearray(61 * 9)
        pixels[4 * 61 + self._marker_x] = 255
        self._pixels = b"P5\n61 9\n255\n" + pixels
        self._sequence += 1

    def read(self, path):
        if path == f"{CAMERA}/1":
            return self._sequence
        if path not in (f"{CAMERA}/2", f"{CAMERA}/3"):
            raise KeyError(path)
        if self._sequence == 0:
            raise RuntimeError("Capture a frame first")
        return self._pixels if path == f"{CAMERA}/2" else self._marker_x


if __name__ == "__main__":
    arm = VirtualArm()
    camera = VirtualCamera(arm)
    arm.write(f"{BASE}/0/0", 30)
    arm.execute(f"{BASE}/2")
    for step in range(3):
        camera.execute(f"{CAMERA}/0")
        print(f"t={step / 2:.1f}s", arm.read(f"{BASE}/4"),
              f"joint={arm.read(f'{BASE}/1/0')} deg",
              f"frame={camera.read(f'{CAMERA}/1')}",
              f"marker_x={camera.read(f'{CAMERA}/3')} px")
        arm.tick(0.5)
