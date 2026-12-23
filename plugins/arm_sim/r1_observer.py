"""Two-view RGB and joint-encoder observations for the seven-axis example."""
import cv2
import numpy as np
from r1_seven import cube_color, marker_color, tag_color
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
        colors.update({f"mark{i}":marker_color(i) for i in range(7)})
        colors.update({f'tag{i}':tag_color(i) for i in range(3)})
        self.camera = TableObserver(env.model, env.data, colors, width=960, height=640)
        self.poses = {}
        self.board_markers = {}
        self.areas = {}
        self.views = ("observer_a", "observer_b")

    def read_view(self, name):
        image = self.camera.render(name)
        height, width = image.shape[:2]
        focal = .5 * height / np.tan(np.deg2rad(self.env.model.camera(name).fovy.item()) / 2)
        intrinsic = np.array([[focal,0,(width-1)/2],[0,focal,(height-1)/2],[0,0,1.]])
        hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)
        hue = hsv[:,:,0].astype(float)
        colored = (hsv[:,:,1] > 145) & (hsv[:,:,2] > 50)
        centers = {}
        self.areas[name] = {}
        for key, target in self.camera.hues.items():
            delta = np.abs(hue-target)
            saturated = hsv[:,:,1] > (222 if key in ("mark4","mark5") else 145)
            mask = (colored & saturated & (np.minimum(delta,180-delta) < 2.4)).astype(np.uint8)
            contours, _ = cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
            if contours:
                outline = max(contours,key=cv2.contourArea)
                moments = cv2.moments(outline)
                if moments["m00"] >= 5:
                    self.areas[name][key] = moments["m00"]
                    centers[key] = np.array([moments["m10"],moments["m01"]])/moments["m00"]
        corners = ["mark0","mark1","mark2","mark6"]
        if name not in self.poses and all(key in centers for key in corners):
            xyz = np.array([[0,0,.002],[.15,0,.002],[0,.15,.002],[.15,.15,.002]])
            uv = np.array([centers[key] for key in corners])
            ok, rv, t = cv2.solvePnP(xyz,uv,intrinsic,None,flags=cv2.SOLVEPNP_IPPE)
            if ok:
                rot = cv2.Rodrigues(rv)[0]
                projected = cv2.projectPoints(xyz,rv,t,intrinsic,None)[0][:,0,:]
                if (np.max(np.linalg.norm(projected-uv,axis=1)) < 1.5
                        and (-rot.T@t)[2,0] > 0):
                    self.poses[name] = intrinsic @ np.column_stack((rot,t))
        return centers

    def landmarks(self):
        left,right = [self.read_view(name) for name in self.views]
        measured = {}
        if all(name in self.poses for name in self.views):
            a,b = [self.poses[name] for name in self.views]
            for key in left.keys() & right.keys():
                h = cv2.triangulatePoints(a,b,left[key][:,None],right[key][:,None])[:,0]
                if abs(h[3]) < 1e-8:
                    continue
                xyz = h/h[3]
                u,v = a@xyz,b@xyz
                if (min(u[2],v[2]) > 0 and
                    max(np.linalg.norm(u[:2]/u[2]-left[key]), np.linalg.norm(v[:2]/v[2]-right[key])) < 4):
                    if isinstance(key, int):
                        corners = np.array([[-.011,-.011,0],[.011,-.011,0],[.011,.011,0],[-.011,.011,0]])
                        square = np.c_[corners+xyz[:3],np.ones(4)].T
                        complete = True
                        for view, projection in zip(self.views,(a,b)):
                            quad = projection@square
                            uv = (quad[:2]/quad[2]).T.astype(np.float32)
                            if self.areas[view][key] < .65 * cv2.contourArea(uv):
                                complete = False
                        if not complete:
                            continue
                    measured[key] = xyz[:3]
        tags = {str(i): measured[f"tag{i}"].tolist() for i in range(3) if f"tag{i}" in measured}
        markers = {str(i): measured[f"mark{i}"].tolist() for i in range(6) if f"mark{i}" in measured}
        # Boards and camera mounts are fixed during a replay. Retain the last
        # triangulated board markers while the moving gripper occludes them.
        self.board_markers.update(markers)
        cubes = [(measured[i]-[0,0,.0122]).tolist() if i in measured else None for i in range(1,10)]
        return dict(base_tags_m=tags, markers_m=self.board_markers.copy(), cubes_m=cubes)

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
    failed = []
    def check(name, value, limit, minimum):
        if value is None or (value <= limit if minimum else value > limit):
            failed.append(dict(check=name, measured_mm=None if value is None else 1000*value,
                               threshold_mm=1000*limit, required=">" if minimum else "<=",
                               gap_mm=None if value is None else 1000*abs(value-limit)))
    if require_lift:
        check("lift", peak, .055, True)
    check("retract", obs["tool_xyz"][2], .055, True)
    check("release", min(obs["finger_positions"]), -.002, True)
    for i, (actual, goal) in enumerate(zip(cubes, expected), start=1):
        err = None if actual is None or goal is None else float(np.linalg.norm(np.subtract(actual, goal)))
        check(f"cube_{i}_placement", err, .008, False)
    return dict(success=bool(success), failed_checks=failed, verdict="uncertain" if uncertain else "positive" if success else "negative",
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
