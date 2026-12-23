"""Run a seven-joint Unitree R1 simulation using the pinned official assets."""
import argparse
import colorsys
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import urlopen
import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np

from r1_dimensions import apply_dimensions

REV = "e2faf3ec17f589db2139c51b020592a4a05f836b"
URL = f"https://raw.githubusercontent.com/unitreerobotics/R1-7A/{REV}/assets/r1arm/"
JOINTS = [f"J{i}" for i in range(1,8)]
HOME = [0,1.2,0,-1.2,0,0,0]


def fetch(root, name):
    path = root/name
    if not path.exists():
        path.parent.mkdir(parents=True,exist_ok=True)
        with urlopen(URL+name,timeout=60) as response:
            data=response.read()
        tmp=path.with_suffix(".download")
        tmp.write_bytes(data)
        tmp.replace(path)
    return path


def scene(root, dimensions=None, *, camera_yaw_deg=0., base_offset_mm=(0., 0.), base_yaw_deg=0.):
    xml=ET.parse(fetch(root,"scene.xml")).getroot()
    apply_dimensions(xml, dimensions)
    names=[m.get("file") for m in xml.findall("asset/mesh")]
    with ThreadPoolExecutor(max_workers=5) as pool:
        list(pool.map(lambda n:fetch(root,"meshes/"+n),names))
    xml.find("compiler").set("meshdir",str((root/"meshes").resolve()))
    for element in [*xml.findall("include"),xml.find("keyframe")]:
        xml.remove(element)
    wb=xml.find("worldbody")
    offset = np.asarray(base_offset_mm, dtype=float)
    if offset.shape != (2,) or not np.isfinite(offset).all():
        raise ValueError("Base offset requires two finite table-frame coordinates in mm")
    base = wb.find("body[@name='base_link']")
    position = np.fromstring(base.get("pos"), sep=" ")
    position[:2] += offset / 1000
    base.set("pos", " ".join(map(str, position)))
    if not np.isfinite(base_yaw_deg):
        raise ValueError("Base yaw must be finite")
    half_angle = np.deg2rad(base_yaw_deg) / 2
    base.set("quat", f"{np.cos(half_angle)} 0 0 {np.sin(half_angle)}")
    ET.SubElement(wb,"camera",name="preview",pos=".55 -.72 .49",xyaxes=".64 .77 0 -.36 .30 .88",fovy="43")
    for name, pos, up in [("observer_a", ".0 -.49 .60", "0 .94 .34"),
                          ("observer_b", ".0 -.04 .60", "0 .94 -.36")]:
        ET.SubElement(wb,"camera",name=name,pos=pos,xyaxes=f"1 0 0 {up}",fovy="34")
    # Oblique view along X sees the cube between the jaws during lifts.
    ET.SubElement(wb,"camera",name="observer_side",pos=".46 -.27 .17",
                  xyaxes="0 1 0 -.31 0 .95",fovy="50")
    if camera_yaw_deg:
        yaw = np.deg2rad(camera_yaw_deg)
        if not np.isfinite(yaw):
            raise ValueError("Camera yaw must be finite")
        c, s = np.cos(yaw), np.sin(yaw)
        rot = np.array([[c,-s,0], [s,c,0], [0,0,1]])
        pivot = np.array([0., -.27, 0.])
        for name in ("preview", "observer_a", "observer_b", "observer_side"):
            cam = wb.find(f"camera[@name='{name}']")
            pos = np.fromstring(cam.get("pos"), sep=" ")
            axes = np.fromstring(cam.get("xyaxes"), sep=" ").reshape(2, 3)
            cam.set("pos", " ".join(map(str, pivot + rot @ (pos - pivot))))
            cam.set("xyaxes", " ".join(map(str, (axes @ rot.T).ravel())))
    for board,kind in enumerate(("source","target")):
        centre = slot(kind,5)
        for corner,offset in enumerate(((-.075,-.075),(.075,-.075),(-.075,.075))):
            i = board*3+corner
            mat = f"board_mark_{i}"
            ET.SubElement(xml.find("asset"),"material",name=mat,emission=".65",specular="0",
                          rgba=" ".join(map(str, (*marker_color(i),1))))
            x,y = centre+offset
            ET.SubElement(wb,"geom",type="cylinder",pos=f"{x} {y} .001",
                          size=".005 .001",material=mat,contype="0",conaffinity="0")
    for kind in ("source","target"):
        for i in range(1,10):
            x,y=slot(kind,i)
            ET.SubElement(wb,"site",type="box",size=".019 .019 .0001",pos=f"{x} {y} .0001",
                          rgba=".16 .44 .38 .7" if kind=="target" else ".38 .38 .55 .7")
            if kind=="source":
                material = f"cube_marker_{i}"
                ET.SubElement(xml.find("asset"),"material",name=material, emission=".65",
                              specular="0",rgba=" ".join(map(str, (*cube_color(i),1))))
                body=ET.SubElement(wb,"body",name=f"cube{i}",pos=f"{x} {y} .012")
                ET.SubElement(body,"freejoint")
                ET.SubElement(body,"geom",type="box",size=".012 .012 .012",mass=".014",
                              friction="1.5 .005 .001",contype="4",conaffinity="7",material=material)
    return mj.MjModel.from_xml_string(ET.tostring(xml,encoding="unicode"))


def marker_color(i):
    return colorsys.hsv_to_rgb(.071+i*.102,.95,.40)


def cube_color(i):
    return colorsys.hsv_to_rgb(((i-1)*.102 + .02)%1, .95, .40)


def slot(kind,i):
    row,col=divmod(i-1,3)
    return np.array([(.085 if kind=="source" else -.085)+(col-1)*.05,-.27+(row-1)*.05])

from cap_harness.resource_environment import Resource

TARGET = Resource("r1-7a", "/33013/0/0")
GRIP = Resource("r1-7a", "/33013/0/1")
STATE = Resource("r1-7a", "/33013/0/2")
DIMENSIONS = Resource("r1-7a", "/33013/0/3")
FRAME = Resource("table-observer", "/33001/0/0")


class Simulation:
    def __init__(self,model):
        self.model=model
        self.data=mj.MjData(model)
        self.data.qpos[:7]=HOME
        self.data.qpos[7:9]=model.joint("dex1_finger_joint_1").range[1]
        self.data.ctrl[:9]=self.data.qpos[:9]
        mj.mj_forward(model,self.data)
        self.renderer=None
        self.frames=[]
        self.recording=False

    def read(self,resource):
        if resource==STATE:
            return dict(q=self.data.qpos[:7].tolist(),dq=self.data.qvel[:7].tolist(),
                        actuator_tau=self.data.qfrc_actuator[:7].tolist(),
                        finger_positions=self.data.qpos[7:9].tolist())
        if resource==FRAME:
            if self.renderer is None:
                self.renderer=mj.Renderer(self.model,height=320,width=480)
            self.renderer.update_scene(self.data,camera="preview")
            return self.renderer.render().copy()
        raise KeyError(resource)

    def advance(self):
        mj.mj_step(self.model,self.data,nstep=10)
        mj.mj_forward(self.model,self.data)
        if self.recording and int(round(self.data.time/.02))%4==0:
            self.frames.append(self.read(FRAME))

    def execute(self,resource,args):
        if resource==TARGET:
            if set(args)!=set(range(7)):
                raise ValueError("Expected seven URDF joint positions")
            target=np.array([args[i] for i in range(7)],float)
            limits=self.model.jnt_range[:7]
            if not np.all(np.isfinite(target)&(target>=limits[:,0])&(target<=limits[:,1])):
                raise ValueError("Joint target outside official model limits")
            start=self.data.qpos[:7].copy()
            for u in np.linspace(0,1,55):
                self.data.ctrl[:7]=start+(target-start)*(.5-.5*np.cos(np.pi*u))
                self.advance()
        elif resource==GRIP:
            travel=float(args[0])
            lower,upper=self.model.joint("dex1_finger_joint_1").range
            if not lower<=travel<=upper:
                raise ValueError("Dex1 finger slide target out of range")
            self.data.ctrl[7:9]=travel
        else:
            raise KeyError(resource)
        for _ in range(20):
            self.advance()

    def close(self):
        if self.renderer:
            self.renderer.close()


def solve(env,tip,rotation):
    m=env.model; d=mj.MjData(m)
    d.qpos[:7]=env.read(STATE)["q"]
    ee=m.site("grasp_tcp").id
    for _ in range(300):
        mj.mj_forward(m,d)
        R=d.site(ee).xmat.reshape(3,3)
        p=d.site(ee).xpos
        pos=tip-p
        rot=sum(np.cross(R[:,i],rotation[:,i]) for i in range(3))*.5
        if np.linalg.norm(pos)<.00025 and np.linalg.norm(R-rotation)<.015:
            return d.qpos[:7].copy()
        jp=np.zeros((3,m.nv));jr=jp.copy()
        mj.mj_jac(m,d,jp,jr,p,m.site_bodyid[ee])
        J=np.vstack([jp[:,:7],.25*jr[:,:7]])
        inc=J.T@np.linalg.solve(J@J.T+.00005*np.eye(6),np.r_[pos,.25*rot])
        d.qpos[:7]=np.clip(d.qpos[:7]+np.clip(inc,-.10,.10),*m.jnt_range[:7].T)
    raise RuntimeError(f"IK failed at {tip}, err={np.linalg.norm(pos):.4f}")


def demonstrate(env, source, target, issue):
    src,dst=slot("source",source),slot("target",target)
    d=env.data
    cube=d.body(f"cube{source}")
    # Tool +X points down, the jaws close along the table's Y axis.
    rotation=np.array([[0,0,1],[0,1,0],[-1,0,0.]])
    def move(xy,z):
        q=solve(env,np.r_[xy,z],rotation)
        issue(TARGET,dict(enumerate(q)))
    issue(GRIP,{0:.002})
    move(src,.095)
    move(src,.015)
    issue(GRIP,{0:-.018})
    move(src,.09)
    if cube.xpos[2]<.055:
        raise RuntimeError(f"Cube was not lifted: {cube.xpos}, fingers={d.qpos[7:9]}, ee={d.site('ee').xpos}")
    move(dst,.09)
    move(dst,.016)
    issue(GRIP,{0:.002})
    move(dst,.09)


def placement_ok(env, source, target):
    for i in range(1,10):
        xy=slot("target",target) if i==source else slot("source",i)
        if np.linalg.norm(env.data.body(f"cube{i}").xpos-np.r_[xy,.012])>.008:
            return False
    return True


def save_video(frames,path):
    import imageio_ffmpeg
    path.parent.mkdir(parents=True,exist_ok=True)
    w=imageio_ffmpeg.write_frames(str(path),(480,320),fps=12.5,codec="libx264",
                                   output_params=["-movflags","+faststart"])
    w.send(None)
    try:
        for frame in frames:w.send(frame.tobytes())
    finally:w.close()


def run(args):
    env=Simulation(scene(args.assets/REV,args.dimensions))
    env.recording=args.video is not None
    dst=slot("target",args.target)
    cube=env.data.body(f"cube{args.source}")
    try:
        demonstrate(env,args.source,args.target,env.execute)
        if not placement_ok(env,args.source,args.target):
            raise RuntimeError("Unexpected final cube poses")
        if args.video:
            save_video(env.frames,args.video)
        print(json.dumps(dict(success=True,source=args.source,target=args.target,
                              error_mm=1000*np.linalg.norm(cube.xpos[:2]-dst),frames=len(env.frames))))
    finally:
        env.close()


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--source",type=int,choices=range(1,10),default=3)
    p.add_argument("--target",type=int,choices=range(1,10),default=7)
    p.add_argument("--assets",type=Path,default=Path("outputs/r1-assets"))
    p.add_argument("--dimensions",type=Path,help="Local length calibration JSON (millimetres)")
    p.add_argument("--video",type=Path)
    run(p.parse_args())
