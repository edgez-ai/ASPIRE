"""Calibrated RGB-D and joint-encoder observations for the seven-axis example."""
import mujoco as mj
import numpy as np
from r1_seven import STATE, cube_color, marker_color
from table_observer import TableObserver


class ObjectTracks:
    """Short-lived occlusion estimates, anchored exclusively by camera observations."""
    def __init__(self):
        self.anchors = {}

    def update(self, time, tool, fingers, observed):
        tool = np.asarray(tool)
        closed = max(fingers) < -.002
        tracks = []
        for i, point in enumerate(observed):
            if point is not None:
                # A nearby closed jaw is a hypothesis; it does not prove a grasp.
                offset = np.subtract(point,tool)
                near = np.linalg.norm(offset[:2]) < .025 and abs(offset[2]) < .035
                self.anchors[i] = (time, point, offset if closed and near else None, closed)
                tracks.append(dict(position=point, source="camera", age_s=0.))
                continue
            anchor = self.anchors.get(i)
            track = dict(position=None, source="unknown", age_s=None)
            if anchor:
                then, seen, offset, was_closed = anchor
                age = time-then
                track["age_s"] = age
                if age <= 2. and closed == was_closed:
                    if closed and offset is not None:
                        track.update(position=(tool+offset).tolist(), source="gripper_translation_estimate")
                    elif not closed and np.linalg.norm(np.subtract(tool,seen)) > .04:
                        track.update(position=list(seen), source="last_seen_static_estimate")
                if closed != was_closed:
                    self.anchors.pop(i,None)
            tracks.append(track)
        return tracks


def board_grids(points):
    markers = {int(i): np.asarray(p) for i, p in points.items()}
    grids = {}
    for board, name in enumerate(("source","target")):
        indices = [board*3+k for k in range(3)]
        if all(i in markers for i in indices):
            a,b,c = (markers[i] for i in indices)
            grid = [a+(b-a)*((k%3+.5)/3)+(c-a)*((k//3+.5)/3) for k in range(9)]
            grids[name] = [[float(v[0]),float(v[1]),float(v[2]-.002)] for v in grid]
    return grids


class ArmObserver:
    def __init__(self, env):
        self.env = env
        colors = {i:cube_color(i) for i in range(1,10)}
        colors.update({f"mark{i}":marker_color(i) for i in range(6)})
        self.camera = TableObserver(env.model, env.data, colors)
        self.markers = {}
        self.tracker = ObjectTracks()
        self.last_time = None
        self.snapshot = None
        self.fk = mj.MjData(env.model)

    def read(self):
        if self.last_time == self.env.data.time:
            return self.snapshot
        enc = self.env.read(STATE)
        self.fk.qpos[:7] = enc["q"]
        mj.mj_forward(self.env.model,self.fk)
        landmarks = self.landmarks()
        cubes = landmarks["cubes_m"]
        grids = board_grids(landmarks["markers_m"])
        self.last_time = self.env.data.time
        tool = self.fk.site("grasp_tcp").xpos.tolist()
        tracks = self.tracker.update(self.last_time, tool, enc["finger_positions"], cubes)
        self.snapshot = dict(grids=grids,tracks=tracks,tool_xyz=tool,
                    finger_positions=enc["finger_positions"], cubes_m=cubes)
        return self.snapshot

    def landmarks(self):
        clouds = [self.camera.points(view) for view in ("observer_a","observer_b","observer_side")]
        for i in range(6):
            key = f"mark{i}"
            samples = [cloud[key] for cloud in clouds[:2] if key in cloud]
            if samples:
                xyz = np.concatenate(samples)
                surface = xyz[(xyz[:,2] > .0016) & (xyz[:,2] < .0024)]
                if len(surface) >= 8:
                    self.markers[i] = np.median(surface,axis=0)
        cubes = []
        for i in range(1,10):
            observed = [c[i] for c in clouds if i in c]
            if not observed:
                cubes.append(None)
                continue
            points = np.concatenate(observed)
            # Workstation bounds reject unrelated background pixels of a similar hue.
            points = points[(abs(points[:,0]) < .19) & (abs(points[:,1]+.27) < .16)
                            & (points[:,2] > .003) & (points[:,2] < .24)]
            if len(points) < 8:
                cubes.append(None)
                continue
            roof = np.quantile(points[:,2], .98)
            xyz = (np.quantile(points,.01,axis=0)+np.quantile(points,.99,axis=0))/2
            xyz[2] = roof-.012
            cubes.append(xyz.tolist())
        return dict(markers_m={str(i): p.tolist() for i, p in self.markers.items()}, cubes_m=cubes)

    def close(self):
        self.camera.close()


def assessment(obs, source, target, peak, *, require_lift=True):
    grids = obs["grids"]
    if set(grids) == {"source","target"}:
        expected = [list(grids["target"][target-1] if i == source else grids["source"][i-1])
                    for i in range(1,10)]
        for position in expected:
            position[2] += .012
    else:
        expected = [None]*9
    cubes = obs["cubes_m"]
    uncertain = expected[0] is None or any(p is None for p in cubes) or (require_lift and peak is None)
    success = (not uncertain and (not require_lift or peak > .055) and min(obs["finger_positions"]) > -.002
               and obs["tool_xyz"][2] > .055 and all(np.linalg.norm(np.subtract(p,q)) <= .008
                                                       for p,q in zip(cubes,expected)))
    return dict(success=bool(success), verdict="uncertain" if uncertain else "positive" if success else "negative",
                measurements=dict(peak_m=peak, fingers_m=obs["finger_positions"], tool_height_m=obs["tool_xyz"][2],
                                  cubes_m=cubes, expected_m=expected),
                error_mm=None if cubes[source-1] is None or expected[0] is None else float(
                    1000*np.linalg.norm(np.subtract(cubes[source-1][:2],expected[source-1][:2]))))

def transfer_origins(observer, source, target):
    state = observer.read()
    cube = state["cubes_m"][source-1]
    if cube is None or set(state["grids"]) != {"source","target"}:
        raise ValueError("Uncertain observation: board markers or target cube not visible")
    src = state["grids"]["source"][source-1]
    if np.linalg.norm(np.subtract(cube[:2],src[:2])) > .025:
        raise ValueError("Observed target cube outside requested source cell")
    return {"pick":[*cube[:2],src[2]], "place":state["grids"]["target"][target-1]}
