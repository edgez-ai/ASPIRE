"""MuJoCo Cartesian arm. Commands are absolute XYZ and jaw opening in metres."""
import colorsys
import mujoco
import numpy as np

from cap_harness.resource_environment import Binding, Resource

CAP, RESET, COMMAND, STATE = [Resource("cartesian-arm", f"/33011/0/{i}") for i in range(4)]
MOTOR_TARGET = Resource("cartesian-arm", "/33011/0/4")
ENCODERS = Resource("cartesian-arm", "/33011/0/5")
FRAME = Resource("table-observer", "/33001/0/0")
VIEW = Resource("table-observer", "/33001/0/2")
CLOUD = Resource("table-observer", "/33001/0/1")
BINDING = Binding(CAP, RESET, COMMAND, {"state":STATE, "objects":CLOUD, "image":FRAME},
                  {"x":0, "y":1, "z":2, "opening":3})
BOUNDS = ((-.24,.24),(-.15,.15),(.015,.16),(.022,.072))


class TableArm:
    def __init__(self, objects, markers):
        self.names = list(objects)
        self.colors = {name:colorsys.hsv_to_rgb(i/len(objects), .95, .95) for i,name in enumerate(objects)}
        blocks = "".join(f'<body name="{name}" pos="{x} {y} .014"><freejoint/><geom type="box" size=".014 .014 .014" mass=".018" rgba="{self.colors[name][0]} {self.colors[name][1]} {self.colors[name][2]} 1"/></body>'
                         for name,(x,y) in objects.items())
        marks = "".join(f'<site type="box" pos="{x} {y} .0001" size=".024 .024 .0001" rgba=".45 .45 .45 .6"/>'
                        for x,y in markers)
        fingers = []
        drives = []
        for name, sign in (("left",-1),("right",1)):
            fingers.append(f'<body pos="{sign*.004} 0 0"><joint name="{name}" type="slide" axis="{sign} 0 0"/><geom type="box" size=".004 .014 .012" mass=".03"/></body>')
            drives.append(f'<position joint="{name}" kp="1300" kv="8"/>')
        self.model = mujoco.MjModel.from_xml_string(f"""
<mujoco><option timestep=".001" integrator="implicitfast"/><default><geom friction="2 .01 .001" condim="4"/></default>
<visual><headlight ambient=".75 .75 .75" diffuse="0 0 0" specular="0 0 0"/></visual>
<worldbody><light pos="0 0 .8" diffuse=".1 .1 .1" specular="0 0 0"/><camera name="overhead" pos="0 0 .72"/>
<geom type="plane" size=".4 .25 .01" rgba=".25 .25 .3 1"/>{marks}{blocks}
<body name="carriage" gravcomp="1"><joint name="x" type="slide" axis="1 0 0"/>
<joint name="y" type="slide" axis="0 1 0"/><joint name="z" type="slide" axis="0 0 1"/>
<geom pos="0 0 .04" type="box" size=".045 .012 .009" mass=".3" contype="0" conaffinity="0"/>
{''.join(fingers)}</body></worldbody><actuator>
<position joint="x" kp="1800" kv="45"/><position joint="y" kp="1800" kv="45"/>
<position joint="z" kp="1800" kv="45"/>{''.join(drives)}</actuator></mujoco>""")
        self.data = mujoco.MjData(self.model)
        self.renderer = None
        self.ready = False
        self.on_motion_tick = None

    def execute(self, resource, args):
        if resource == RESET:
            mujoco.mj_resetData(self.model,self.data)
            for name,value in zip(("x","y","z","left","right"),(0,0,.12,.036,.036)):
                self.data.joint(name).qpos[0] = value
            self.data.ctrl[:] = (0,0,.12,.036,.036)
            mujoco.mj_forward(self.model,self.data)
            self.ready = True
        elif resource in (COMMAND, MOTOR_TARGET) and self.ready:
            if set(args) != set(range(4)):
                raise ValueError("Expected XYZ and opening")
            values = [float(args[i]) for i in range(4)]
            if not all(lo<=v<=hi for v,(lo,hi) in zip(values,BOUNDS)):
                raise ValueError("Command outside workspace")
            x,y,z,width = values
            # Interpolate motor targets to avoid unrealistically abrupt accelerations.
            start = self.data.ctrl.copy()
            for ctrl in np.linspace(start,[x,y,z,width/2,width/2],101)[1:]:
                self.data.ctrl[:] = ctrl
                mujoco.mj_step(self.model,self.data,nstep=8)
                if self.on_motion_tick is not None:
                    self.on_motion_tick()
        else:
            raise ValueError("Unknown command or missing reset")
        mujoco.mj_step(self.model,self.data,nstep=220)
        mujoco.mj_forward(self.model,self.data)

    def read(self, resource):
        if resource == CAP:
            return dict(frame="table",action_space={k:dict(minimum=lo,maximum=hi,unit="m")
                        for k,(lo,hi) in zip(BINDING.arguments,BOUNDS)})
        if not self.ready:
            raise RuntimeError("Reset required")
        if resource == ENCODERS:
            return [float(self.data.joint(k).qpos[0]) for k in ("x","y","z")] + [
                float(sum(self.data.joint(k).qpos[0] for k in ("left","right")))]
        if resource == STATE:
            return dict(xyz=self.data.body("carriage").xpos.tolist(),
                        opening=float(sum(self.data.joint(k).qpos[0] for k in ("left","right"))),
                        terminated=False,truncated=False)
        raise KeyError(resource)

    def close(self):
        pass
