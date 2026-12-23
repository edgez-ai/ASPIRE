"""Separate read-only simulated RGB-D observer, calibrated in the table frame."""
import colorsys
import cv2
import mujoco
import numpy as np
from table_arm import CLOUD, FRAME, VIEW


class TableObserver:
    def __init__(self, model, data, colors, *, height=320, width=480):
        self.model, self.data = model, data
        self.renderer = mujoco.Renderer(model,height=height,width=width)
        self.hues = {name:colorsys.rgb_to_hsv(*rgb)[0]*180 for name,rgb in colors.items()}

    VIEWS = {"front":(0,-.52,.46), "back":(0,.52,.46), "diagonal":(.29,-.48,.46)}

    def set_view(self, name):
        position = np.array(self.VIEWS[name])
        backward = position / np.linalg.norm(position)
        right = np.cross([0,0,1],backward)
        right /= np.linalg.norm(right)
        rotation = np.column_stack((right,np.cross(backward,right),backward))
        cam = self.model.camera("overhead")
        cam.pos[:] = position
        mujoco.mju_mat2Quat(cam.quat,rotation.ravel())
        mujoco.mj_forward(self.model,self.data)

    def render(self, name):
        self.renderer.update_scene(self.data,camera=name)
        return self.renderer.render().copy()

    def points(self,name, *, camera_frame=False):
        rgb=self.render(name)
        hsv=cv2.cvtColor(rgb,cv2.COLOR_RGB2HSV)
        self.renderer.enable_depth_rendering()
        try:
            depth=self.renderer.render().copy()
        finally:
            self.renderer.disable_depth_rendering()
        height,width=depth.shape
        focal=.5*height/np.tan(np.deg2rad(self.model.camera(name).fovy.item())/2)
        # Fixed workspace cameras use their installation calibration, including
        # when constructing geometry for an otherwise unobserved part of the scene.
        cam = self.model.camera(name)
        if camera_frame:
            rotation, translation = np.eye(3), np.zeros(3)
        elif int(cam.bodyid.item()) == 0:
            rotation = np.empty(9)
            mujoco.mju_quat2Mat(rotation, cam.quat)
            rotation, translation = rotation.reshape(3,3), cam.pos
        else:
            mount = self.data.camera(name)
            rotation, translation = mount.xmat.reshape(3,3), mount.xpos
        observations={}
        for obj,hue in self.hues.items():
            delta=np.abs(hsv[:,:,0].astype(float)-hue)
            mask=(np.minimum(delta,180-delta)<4)&(hsv[:,:,1]>130)&(hsv[:,:,2]>45)
            # Ignore isolated antialiasing pixels.
            mask=cv2.morphologyEx(mask.astype(np.uint8),cv2.MORPH_OPEN,np.ones((3,3),np.uint8))
            y,x=np.nonzero(mask)
            if len(x)<8:
                continue
            z=depth[y,x]
            local=np.column_stack(((x-(width-1)/2)*z/focal,((height-1)/2-y)*z/focal,-z))
            observations[obj]=local@rotation.T+translation
        return observations

    def read(self,resource):
        if resource == FRAME:
            return self.render("overhead")
        if resource!=CLOUD:
            raise KeyError(resource)
        top=self.points("overhead")

        result={}
        for name in self.hues:
            cloud=top.get(name)
            if cloud is None:
                result[name]=None
                continue
            # Estimate the centre from visible surfaces of the known 28 mm cube.
            surface=np.quantile(cloud[:,2],.97)
            roof=cloud[cloud[:,2]>=surface-.0015]
            xyz=np.median(roof,axis=0)
            xyz[2]=surface-.014
            result[name]=xyz.tolist()
        return result

    def close(self):
        self.renderer.close()


class DeviceSession:
    """Route by endpoint identity. Only the arm endpoint exposes Execute."""
    def __init__(self, arm):
        self.arm=arm
        self.observer=TableObserver(arm.model,arm.data,arm.colors)

    def read(self,resource):
        if resource.endpoint=="table-observer":
            return self.observer.read(resource)
        return self.arm.read(resource)

    def execute(self,resource,args):
        if resource == VIEW:
            self.observer.set_view(args[0])
            return
        if resource.endpoint!="cartesian-arm":
            raise ValueError("Observer is read-only")
        self.arm.execute(resource,args)

    def close(self):
        self.observer.close()
        self.arm.close()
